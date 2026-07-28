import sys
from sqlalchemy import create_engine
import pandas as pd
from churn_pipeline.schema import ALL_FEATURES, ID_COLUMN, LEAKY_FEATURES, TARGET

CSV = "ML_DATASET_FINAL.csv"
SNAP = "2026-06-01"

df = pd.read_csv(CSV)
print(f"Read {len(df):,} rows, {len(df.columns)} columns")

leaks = [c for c in LEAKY_FEATURES if c in df.columns]
if leaks:
    print("Dropping leakage columns:", leaks)
    df = df.drop(columns=leaks)

needed = [ID_COLUMN, TARGET, *ALL_FEATURES]
missing = [c for c in needed if c not in df.columns]
if missing:
    print("\nERROR: CSV is missing these columns:")
    for c in missing:
        print("   -", c)
    sys.exit(1)

keep = df[needed].copy()
keep["snapshot_date"] = pd.Timestamp(SNAP)
create_engine("sqlite:///./analytics.db").execution_options()
keep.to_sql("customer_features", create_engine("sqlite:///./analytics.db"),
            if_exists="replace", index=False)
print(f"\nDone: {len(keep):,} rows, snapshot_date={SNAP}, churn rate={keep[TARGET].mean():.1%}")