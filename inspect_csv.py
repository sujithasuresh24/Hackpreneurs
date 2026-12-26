import pandas as pd

files = [
    "data/raw/retail_master_sales.csv",
    "data/processed/retail_cleaned.csv",
    "data/processed/retail_features.csv",
    "data/processed/retail_future_waste.csv"
]

for file in files:
    df = pd.read_csv(file)
    print("\n" + "=" * 60)
    print("FILE:", file)
    print("RECORDS:", len(df))
    print("COLUMNS:", len(df.columns))
    print(list(df.columns))
