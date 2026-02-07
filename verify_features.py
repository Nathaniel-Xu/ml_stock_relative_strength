import pandas as pd
import os

DATA_DIR = 'ml_relative_strength/data'
fpath = os.path.join(DATA_DIR, 'quarterly_features.parquet')

if not os.path.exists(fpath):
    print("File not found!")
    exit(1)

df = pd.read_parquet(fpath)
print(f"Loaded {len(df)} rows.")
print("Columns:", df.columns.tolist())

new_features = ['AssetTurnover', 'BuybackYield', 'Insider_Buy_Rel_MC', 'Inst_Flow_Pct']
new_features_rel = [f + '_Rel' for f in new_features]

print("\n--- New Feature Stats ---")
print(df[new_features + new_features_rel].describe().T)

print("\n--- Missing Values ---")
print(df[new_features + new_features_rel].isnull().sum())
