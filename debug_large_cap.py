import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
import os

DATA_DIR = 'ml_relative_strength/data'

def debug_large_cap():
    print("Loading Quarterly Features...")
    df = pd.read_parquet(os.path.join(DATA_DIR, 'quarterly_features.parquet'))
    
    # 1. Filter LARGE CAPS ONLY (> 10B)
    print("Filtering for Large Caps (> $10B)...")
    df = df[df['Mvc'] > 10e9].copy()
    print(f"Large Cap Rows: {len(df)}")
    
    # 2. Calculate Targets (Top Quartile of Large Caps)
    print("Calculating Targets...")
    mask_train = df['Ret_90D'].notna()
    df.loc[mask_train, 'Quartile'] = df.loc[mask_train].groupby('ReportMonth')['Ret_90D'].transform(
        lambda x: pd.qcut(x, 4, labels=False, duplicates='drop') if len(x) > 20 else np.nan
    )
    df['Target'] = 0.0
    df.loc[df['Quartile'] == 3, 'Target'] = 1.0
    
    # 3. Features (Same as before)
    features = ['EarningsYield_Rel', 'FCF_Yield_Rel', 'ROE_Rel', 'DebtToEquity_Rel', 'Rev_Growth_QoQ_Rel', 'GrossMargin_Rel']
    target = 'Target'
    
    # 4. Train/Test Split
    train_df = df.dropna(subset=['Target'] + features)
    
    # 5. Train Model
    print("Training XGBoost on Large Caps Only...")
    X = train_df[features]
    y = train_df[target]
    
    # Time Series Split Validation
    tscv = TimeSeriesSplit(n_splits=5)
    aucs = []
    
    for train_index, val_index in tscv.split(X):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]
        
        model = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05, n_jobs=-1, random_state=42
        )
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        score = roc_auc_score(y_val, probs)
        aucs.append(score)
        print(f"Fold AUC: {score:.4f}")
        
    print(f"\nAverage Large Cap AUC: {np.mean(aucs):.4f}")
    
    # Feature Importance
    model.fit(X, y) # Fit full
    imps = pd.DataFrame({'Feature': features, 'Importance': model.feature_importances_})
    print("\nFeature Importance (Large Cap Specific):")
    print(imps.sort_values('Importance', ascending=False))

if __name__ == '__main__':
    debug_large_cap()
