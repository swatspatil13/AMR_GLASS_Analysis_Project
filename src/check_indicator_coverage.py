
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "outputs" / "processed"
    / "AMR_GLASS_MASTER.csv"
)

df = pd.read_csv(DATA_PATH)

codes = [
    "AMRGLASS_SURVL01",
    "AMRGLASS_SURVL02",
    "AMRGLASS_SURVL03",
    "AMRGLASS_SURVL04",
    "AMRGLASS_SURVL05"
]

regions = ["AFR", "AMR", "EMR", "EUR", "SEAR", "WPR"]
years = [2017, 2018, 2019, 2020]

expected = pd.MultiIndex.from_product(
    [regions, years],
    names=["Region", "Year"]
)

print("\nNUMERICAL INDICATOR COVERAGE")
print("=" * 70)

for code in codes:

    subset = df[df["IndicatorCode"] == code].copy()

    subset["TimeDimensionValue"] = pd.to_numeric(
        subset["TimeDimensionValue"],
        errors="coerce"
    )

    available = (
        subset[
            ["SpatialDimensionValueCode", "TimeDimensionValue"]
        ]
        .drop_duplicates()
        .set_index(
            ["SpatialDimensionValueCode", "TimeDimensionValue"]
        )
    )

    missing = expected.difference(available.index)

    print(f"\n{code}")
    print("Available profiles:", len(available))
    print("Missing profiles:", len(missing))

    for region, year in missing:
        print(f"  - {region}, {year}")

print("\nCOVERAGE CHECK COMPLETED")
