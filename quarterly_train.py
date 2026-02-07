import pandas as pd
import numpy as np
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, precision_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split
import os

DATA_DIR = 'ml_relative_strength/data'
MODEL_DIR = 'ml_relative_strength/models'

import argparse

def train_and_predict(growth_threshold=0.10):
    if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)

    print("Loading Quarterly Features...")
    df = pd.read_parquet(os.path.join(DATA_DIR, 'quarterly_features.parquet'))
    print(f"DEBUG: Loaded Columns: {df.columns.tolist()}")
    
    # FILTER: Exclude Microcaps (< $500M) -- REMOVED per user request
    # We will include all stocks but segment the predictions.
    print(f"Total Rows: {len(df)}")
    
    # Define Categories EARLY
    conditions = [
        (df['Mvc'] < 500e6),
        (df['Mvc'] >= 500e6) & (df['Mvc'] < 2e9),
        (df['Mvc'] >= 2e9) & (df['Mvc'] < 10e9),
        (df['Mvc'] >= 10e9)
    ]
    choices = ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']
    df['Category'] = np.select(conditions, choices, default='Unknown')

    all_predictions = []
    
    # ITERATE OVER CATEGORIES: Train 4 Separate Models
    for cat in ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']:
        print(f"\n{'='*40}")
        print(f"TRAINING MODEL: {cat.upper()}")
        print(f"{'='*40}")
        
        # Filter Data
        cat_df = df[df['Category'] == cat].copy()
        
        if len(cat_df) < 1000:
            print(f"Skipping {cat} (Not enough data: {len(cat_df)})")
            continue

        # Re-calculate Targets LOCALLY (Top Quartile of THIS Category)
        # This is now naturally stratified because we dataset is pre-filtered.
        mask_train = cat_df['Ret_90D'].notna()
        cat_df.loc[mask_train, 'Quartile'] = cat_df.loc[mask_train].groupby('ReportMonth')['Ret_90D'].transform(
            lambda x: pd.qcut(x, 4, labels=False, duplicates='drop') if len(x) > 20 else np.nan
        )
        cat_df['Target'] = 0.0
        cat_df.loc[cat_df['Quartile'] == 3, 'Target'] = 1.0
        cat_df.loc[~mask_train, 'Target'] = np.nan
        
        # Normalize Features LOCALLY (Z-Score within this Category)
        # This is crucial. A "High Yield" for a Tech Large Cap is different than for a Utility Micro Cap.
        cols_to_norm = [
            'EarningsYield_Rel', 'FCF_Yield_Rel', 'ROE_Rel', 'DebtToEquity_Rel', 'Rev_Growth_QoQ_Rel', 'GrossMargin_Rel',
            'AssetTurnover_Rel', 'BuybackYield_Rel', 'Insider_Buy_Rel_MC_Rel', 'Inst_Flow_Pct_Rel', 
            'Rev_Growth_YoY_Rel', 'Rev_Growth_YoY_Lag4_Rel', 'Rev_Growth_YoY_Lag8_Rel'
        ]
        
        for c in cols_to_norm:
            # Basic validation
            if c not in cat_df.columns: continue

            grouped = cat_df.groupby(['ReportMonth', 'Sector'])[c]
            mean = grouped.transform('mean')
            std = grouped.transform('std')
            cat_df[c] = (cat_df[c] - mean) / (std + 1e-6)
            cat_df[c] = cat_df[c].fillna(0.0)

        # Train/Test Split
        train_df = cat_df.dropna(subset=['Target'])
        predict_df = cat_df[cat_df['Target'].isna()].copy()
        
        # FRESHNESS FILTER
        # Only predict on reports from the last 150 days (allowing for some delay)
        # Using 'today'
        predict_df['ReportDate'] = pd.to_datetime(predict_df['ReportDate'])
        freshness_cutoff = pd.Timestamp.now() - pd.Timedelta(days=150)
        original_pred_count = len(predict_df)
        predict_df = predict_df[predict_df['ReportDate'] > freshness_cutoff]
        if original_pred_count > 0:
            print(f"  Freshness Filter: Dropped {original_pred_count - len(predict_df)} old/stale records.")
        
        # STABLE GROWTH FILTER
        # Apply strict growth filter to candidates (Consistent with Backtest)
        initial_len = len(predict_df)
        mask_growth = (
            (predict_df['Rev_Growth_YoY'] > growth_threshold) & 
            (predict_df['Rev_Growth_YoY_Lag4'] > growth_threshold) & 
            (predict_df['Rev_Growth_YoY_Lag8'] > growth_threshold)
        )
        predict_df = predict_df[mask_growth]
        print(f"  Growth Filter (> {growth_threshold:.0%}): Dropped {initial_len - len(predict_df)} candidates. Remaining: {len(predict_df)}")

        print(f"Training Samples: {len(train_df)}")
        print(f"Prediction Candidates: {len(predict_df)}")
        
        features = [
             'EarningsYield_Rel', 'FCF_Yield_Rel', 'ROE_Rel', 'DebtToEquity_Rel', 'Rev_Growth_QoQ_Rel', 'GrossMargin_Rel',
             'AssetTurnover_Rel', 'BuybackYield_Rel', 'Insider_Buy_Rel_MC_Rel', 'Inst_Flow_Pct_Rel'
        ]
        target = 'Target'
        
        # XGBoost (Moat Model Constraints)
        # Original 6: (1,1,1,-1,1,1) -> Earnings, FCF, ROE, Debt(-), Rev, GrossMargin
        # New 4: (1,1,1,1) -> AssetTurn(Efficiency), Buyback(Return), Insider(Confidence), Inst(Flow)
        # Total 10: (1,1,1,-1,1,1, 1,1,1,1)
        constraints = "(1,1,1,-1,1,1,1,1,1,1)"
        model = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05, 
            scale_pos_weight=3, # Restoring class weight to handle 25% target
            monotone_constraints=constraints, n_jobs=-1, random_state=42
        )
        
        # Validation
        train_size = int(len(train_df) * 0.8)
        X = train_df[features]
        y = train_df[target]
        X_train, X_val = X.iloc[:train_size], X.iloc[train_size:]
        y_train, y_val = y.iloc[:train_size], y.iloc[train_size:]
        
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        try:
            auc = roc_auc_score(y_val, val_probs)
            print(f"Category AUC Score: {auc:.4f}")
        except ValueError:
            print("AUROC skipped (all one class?)")
        
        # Feature Importance
        imps = pd.DataFrame({'Feature': features, 'Importance': model.feature_importances_})
        print(imps.sort_values('Importance', ascending=False).head(5))
        
        # Function to save model if needed
        model_name = f"model_{cat.replace(' ', '_').lower()}.json"
        model.save_model(os.path.join(MODEL_DIR, model_name))

        # Predict
        if not predict_df.empty:
            X_pred = predict_df[features]
            probs = model.predict_proba(X_pred)[:, 1]
            predict_df['Probability'] = probs
            all_predictions.append(predict_df)

    # Combine All Predictions
    print(f"\n{'='*40}")
    print("CONSOLIDATING PREDICTIONS")
    print(f"{'='*40}")
    
    if not all_predictions:
        print("No predictions generated.")
        return

    full_predict_df = pd.concat(all_predictions)
    
    # Calculate Freshness (Days Since Report)
    # Using 'today' as the reference point for freshness
    full_predict_df['ReportDate'] = pd.to_datetime(full_predict_df['ReportDate'])
    full_predict_df['DaysSinceReport'] = (pd.Timestamp.now() - full_predict_df['ReportDate']).dt.days

    # Rank and Print Top 20 for EACH Category
    cols = ['Ticker', 'ReportDate', 'DaysSinceReport', 'Probability', 'Category', 'EarningsYield_Rel', 'ROE_Rel', 'Insider_Buy_Rel_MC_Rel', 'Inst_Flow_Pct_Rel']
    
    for cat in ['Large Cap', 'Mid Cap', 'Small Cap', 'Micro Cap']:
        print(f"\nTOP 20 PICKS: {cat.upper()}")
        subset = full_predict_df[full_predict_df['Category'] == cat].sort_values('Probability', ascending=False)
        print(subset[cols].head(20).to_string(index=False))
        
    out_path = os.path.join(DATA_DIR, 'quarterly_predictions_clean.csv')
    
    # Save CLEAN Output (Only user-facing columns)
    output_cols = ['Ticker', 'ReportDate', 'DaysSinceReport', 'Sector', 'Category', 'Probability', 
                   'EarningsYield_Rel', 'ROE_Rel', 'DebtToEquity_Rel', 
                   'FCF_Yield_Rel', 'Rev_Growth_QoQ_Rel', 'GrossMargin_Rel',
                   'AssetTurnover_Rel', 'BuybackYield_Rel', 'Insider_Buy_Rel_MC_Rel', 'Inst_Flow_Pct_Rel']
    
    # Ensure columns exist (ReportDate might be 'Date' depending on upstream, but checking standard cols)
    print("DEBUG: Available columns in prediction df:", full_predict_df.columns.tolist())
    final_cols = [c for c in output_cols if c in full_predict_df.columns]
    
    full_predict_df.sort_values('Probability', ascending=False)[final_cols].to_csv(out_path, index=False)
    print(f"\nSaved CLEAN predictions to {out_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--growth_threshold', type=float, default=0.10, help='YoY Revenue Growth threshold (stable for 3 yrs)')
    args = parser.parse_args()
    
    train_and_predict(growth_threshold=args.growth_threshold)
