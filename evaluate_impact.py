import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
import sys

# Load Data
print("Loading data...")
try:
    df_full = pd.read_parquet('ml_relative_strength/data/quarterly_features.parquet')
except FileNotFoundError:
    print("Error: ml_relative_strength/data/quarterly_features.parquet not found.")
    sys.exit(1)

# Define Feature Sets
BASE_FEATURES = [
    'EarningsYield_Rel',
    'FCF_Yield_Rel',
    'ROE_Rel',
    'DebtToEquity_Rel',
    'Rev_Growth_QoQ_Rel',
    'GrossMargin_Rel'
]

# Monotonic constraints for Base: Earning(1), FCF(1), ROE(1), D/E(-1), Growth(1), Margin(1)
# Base constraint string: (1, 1, 1, -1, 1, 1)
BASE_CONSTRAINTS = "(1,1,1,-1,1,1)"

NEW_FEATURES = [
    'AssetTurnover_Rel',
    'BuybackYield_Rel',
    'Insider_Buy_Rel_MC_Rel',
    'Inst_Flow_Pct_Rel'
]

# New features constraints: All positive (1, 1, 1, 1)
EXPANDED_FEATURES = BASE_FEATURES + NEW_FEATURES
EXPANDED_CONSTRAINTS = "(1,1,1,-1,1,1,1,1,1,1)"

TARGET = 'Target_TopQuartile'
# Note: In quarterly_features.py, target column is named 'Target'
if 'Target' in df_full.columns:
    TARGET = 'Target'

# Define Categories using 'Mvc' (Market Value)
# Micro < 500M, Small < 2B, Mid < 10B, Large > 10B
CATEGORIES = {
    'Micro Cap': (0, 500e6), # Adjusted from 10e6 to 0 to capture all strict micros
    'Small Cap': (500e6, 2e9),
    'Mid Cap': (2e9, 10e9),
    'Large Cap': (10e9, 1e12)
}

results = []

print(f"\n{'='*60}")
print(f"{'Category':<12} | {'Model':<10} | {'AUC':<8} | {'Lift':<8}")
print(f"{'-'*60}")

for cat_name, (min_cap, max_cap) in CATEGORIES.items():
    # Filter by Category
    df_cat = df_full[(df_full['Mvc'] >= min_cap) & 
                     (df_full['Mvc'] < max_cap)].copy()
    
    if len(df_cat) < 1000:
        print(f"Skipping {cat_name}: Not enough data ({len(df_cat)})")
        continue

    # Identify Target: 
    # The 'Target' in the file might be for the *whole* dataset. 
    # Ideally we re-calculate Quartiles within the filtered set for fairness, 
    # but the training script does that.
    # Let's approximate by using the pre-calculated Target if it exists, 
    # BUT wait, quarterly_features.py calculates 'Target' (Top Quartile).
    # Since we are filtering by MVC, extracting the pre-calc target is fine for a quick impact test.
    # However, quarterly_train.py re-calculates it per category!
    # Let's Mimic quarterly_train.py logic for fairness.
    
    # Re-calculate Target specific to this category subset
    # df_cat['Ret_90D'] is the raw return.
    mask_train = df_cat['Ret_90D'].notna()
    
    # We need ReportMonth
    if 'ReportDate' in df_cat.columns and 'ReportMonth' not in df_cat.columns:
         df_cat['ReportMonth'] = df_cat['ReportDate'].dt.to_period('M')

    if mask_train.sum() < 100:
         print(f"Skipping {cat_name}: Not enough training targets")
         continue

    # Calculate Quartile per Month
    df_cat.loc[mask_train, 'Quartile'] = df_cat.loc[mask_train].groupby('ReportMonth')['Ret_90D'].transform(
        lambda x: pd.qcut(x, 4, labels=False, duplicates='drop') if len(x) > 20 else np.nan
    )
    df_cat['LocalTarget'] = 0.0
    df_cat.loc[df_cat['Quartile'] == 3, 'LocalTarget'] = 1.0
    # Filter only rows with valid target for training
    df_train_valid = df_cat[mask_train].dropna(subset=['LocalTarget']).copy()
    
    # Split Train/Test (Time Split)
    dates = sorted(df_train_valid['ReportDate'].unique())
    split_idx = int(len(dates) * 0.8)
    split_date = dates[split_idx]
    
    train = df_train_valid[df_train_valid['ReportDate'] < split_date]
    test = df_train_valid[df_train_valid['ReportDate'] >= split_date]
    
    if len(test) == 0:
        print(f"Skipping {cat_name}: No test data")
        continue
        
    y_train = train['LocalTarget']
    y_test = test['LocalTarget']
    
    # 1. BASELINE
    X_train_base = train[BASE_FEATURES]
    X_test_base = test[BASE_FEATURES]
    
    model_base = xgb.XGBClassifier(
        n_estimators=100, # Faster for eval
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary:logistic',
        n_jobs=-1,
        monotone_constraints=BASE_CONSTRAINTS,
        scale_pos_weight=3,
        random_state=42
    )
    model_base.fit(X_train_base, y_train, verbose=False)
    preds_base = model_base.predict_proba(X_test_base)[:, 1]
    auc_base = roc_auc_score(y_test, preds_base)
    
    # 2. EXPANDED
    X_train_exp = train[EXPANDED_FEATURES]
    X_test_exp = test[EXPANDED_FEATURES]
    
    model_exp = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary:logistic',
        n_jobs=-1,
        monotone_constraints=EXPANDED_CONSTRAINTS,
        scale_pos_weight=3,
        random_state=42
    )
    model_exp.fit(X_train_exp, y_train, verbose=False)
    preds_exp = model_exp.predict_proba(X_test_exp)[:, 1]
    auc_exp = roc_auc_score(y_test, preds_exp)
    
    lift = auc_exp - auc_base
    
    print(f"{cat_name:<12} | Base       | {auc_base:.4f}   | -")
    print(f"{cat_name:<12} | Expanded   | {auc_exp:.4f}   | {lift:+.4f}")
    
    # Quick Feat Imp check
    imps = pd.DataFrame({'Feature': EXPANDED_FEATURES, 'Gain': model_exp.feature_importances_})
    imps = imps.sort_values('Gain', ascending=False)
    # Check if any NEW feature is in top 5
    top_5 = imps.head(5)['Feature'].tolist()
    new_in_top = [f for f in NEW_FEATURES if f in top_5]
    print(f"   Top 5 Feats: {top_5}")
    if new_in_top:
        print(f"   New Feats in Top 5: {new_in_top}")
    else:
        print(f"   New Feats in Top 5: None")

    results.append({
        'Category': cat_name,
        'Base_AUC': auc_base,
        'Exp_AUC': auc_exp,
        'Lift': lift
    })

print(f"{'='*60}")
if results:
    avg_lift = np.mean([r['Lift'] for r in results])
    print(f"\nAverage AUC Lift: {avg_lift:+.4f}")
else:
    print("No results generated.")
