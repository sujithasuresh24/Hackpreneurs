import pandas as pd

files = [
    "data/processed/retail_cleaned.csv",
    "data/processed/retail_features.csv",
    "data/processed/retail_future_waste.csv"
]

for file in files:
    df = pd.read_csv(file, nrows=1000)
    print("\n" + "=" * 55)
    print("FILE:", file)
    print(df.dtypes.to_string())
