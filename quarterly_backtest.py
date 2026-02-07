import pandas as pd
import numpy as np
import xgboost as xgb
import os
import argparse
from datetime import timedelta

# Configuration
DATA_DIR = 'ml_relative_strength/data'
FEATURES_FILE = os.path.join(DATA_DIR, 'quarterly_features.parquet')
PRICES_FILE = os.path.join(DATA_DIR, 'sharadar_sep.parquet')
TRANSACTIONS_FILE = os.path.join(DATA_DIR, 'backtest_transactions.csv')
RESULTS_FILE = os.path.join(DATA_DIR, 'backtest_results.csv')

FEATURES = [
    'EarningsYield_Rel', 'FCF_Yield_Rel', 'ROE_Rel', 'DebtToEquity_Rel', 
    'Rev_Growth_QoQ_Rel', 'GrossMargin_Rel', 'AssetTurnover_Rel', 
    'BuybackYield_Rel', 'Insider_Buy_Rel_MC_Rel', 'Inst_Flow_Pct_Rel'
]
CONSTRAINTS = "(1,1,1,-1,1,1,1,1,1,1)"

def load_data():
    print("Loading Features...")
    df_features = pd.read_parquet(FEATURES_FILE)
    df_features['ReportDate'] = pd.to_datetime(df_features['ReportDate'])
    
    print("Loading Prices...")
    df_prices = pd.read_parquet(PRICES_FILE)
    df_prices['date'] = pd.to_datetime(df_prices['date'])
    # Optimization: Set Index for O(1) lookup
    df_prices = df_prices.set_index('date').sort_index()
    # We will filter by ticker in memory or us groupby. 
    # Actually, let's just keep it simple but optimize lookup.
    # New strategy: Pre-filter prices to only tickers we care about? No, we don't know them yet.
    # BEST: MultiIndex (Ticker, Date) is fast.
    df_prices = df_prices.reset_index().set_index(['ticker', 'date']).sort_index()
    return df_features, df_prices

def get_market_cap_bucket(mvc):
    if mvc < 500e6: return 'Micro Cap'
    if mvc < 2e9: return 'Small Cap'
    if mvc < 10e9: return 'Mid Cap'
    return 'Large Cap'

def train_models(train_df):
    """
    Trains 4 specialized models based on historical data available at 'trade_date'.
    """
    models = {}
    
    # Add Category column if missing
    if 'Category' not in train_df.columns:
        conditions = [
            (train_df['Mvc'] < 500e6),
            (train_df['Mvc'] >= 500e6) & (train_df['Mvc'] < 2e9),
            (train_df['Mvc'] >= 2e9) & (train_df['Mvc'] < 10e9),
            (train_df['Mvc'] >= 10e9)
        ]
        choices = ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']
        train_df['Category'] = np.select(conditions, choices, default='Unknown')
    
    for cat in ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']:
        cat_df = train_df[train_df['Category'] == cat].copy()
        
        if len(cat_df) < 100: # Minimal data check
            models[cat] = None
            continue
            
        # Target Engineering (Same as production)
        # We need to re-engineer targets because the 'train_df' is a slice of history
        # Using the pre-calculated Ret_90D from the features file is VALID because 
        # we filter for ReportDate + 90 < TradeDate.
        
        mask_train = cat_df['Ret_90D'].notna()
        cat_df.loc[mask_train, 'Quartile'] = cat_df.loc[mask_train].groupby('ReportMonth')['Ret_90D'].transform(
            lambda x: pd.qcut(x, 4, labels=False, duplicates='drop') if len(x) > 20 else np.nan
        )
        cat_df['Target'] = 0.0
        cat_df.loc[cat_df['Quartile'] == 3, 'Target'] = 1.0 # Top Quartile
        cat_df.loc[~mask_train, 'Target'] = np.nan
        
        final_train = cat_df.dropna(subset=['Target'])
        
        if len(final_train) < 50:
            models[cat] = None
            continue
            
        model = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05, 
            scale_pos_weight=3, 
            monotone_constraints=CONSTRAINTS, n_jobs=-1, random_state=42, verbosity=0
        )
        
        X = final_train[FEATURES]
        y = final_train['Target']
        
        model.fit(X, y)
        models[cat] = model
        
    return models

def get_price_at_date(prices_df, ticker, date, window=5):
    """
    Finds the close price for a ticker on or closely before a date using MultiIndex.
    prices_df is indexed by (ticker, date).
    """
    try:
        # Get all rows for this ticker (slice)
        # Slicing a MultiIndex is acceptable speed
        
        # Efficient slice
        series = prices_df.loc[ticker] # Now indexed by date
        
        # asof lookup
        # standard 'asof' requires sorted index
        idx = series.index.asof(date)
        
        if pd.isna(idx):
            return None, None
            
        # Check window
        if (date - idx).days > window:
            return None, None
            
        row = series.loc[idx]
        # logic handles duplicate dates? sharadar usually unique.
        if isinstance(row, pd.DataFrame): row = row.iloc[-1]
            
        return row['closeadj'], idx
        
    except KeyError:
        return None, None

def run_backtest(test_mode=False, growth_threshold=0.10):
    df_features, df_prices = load_data()
    
    start_date = '2022-01-01' if test_mode else '2014-01-01'
    end_date = '2024-01-01'
    trade_dates = pd.date_range(start_date, end_date, freq='QS')
    
    transactions = []
    
    # Cache buckets for optimization
    conditions = [
        (df_features['Mvc'] < 500e6),
        (df_features['Mvc'] >= 500e6) & (df_features['Mvc'] < 2e9),
        (df_features['Mvc'] >= 2e9) & (df_features['Mvc'] < 10e9),
        (df_features['Mvc'] >= 10e9)
    ]
    choices = ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']
    df_features['Category'] = np.select(conditions, choices, default='Unknown')

    print(f"Starting Backtest: {start_date} to {end_date}")
    print(f"Growth Filter Threshold: > {growth_threshold:.0%}")
    
    for i, trade_date in enumerate(trade_dates[:-1]): # No return for the very last date
        next_trade_date = trade_dates[i+1]
        print(f"\nProcessing Quarter: {trade_date.date()} -> {next_trade_date.date()}")
        
        # 1. Define Training Data (Past)
        # Strictly ensure no lookahead: ReportDate + 90 days must be BEFORE Trade Date
        # Only use data where we know the 90D outcome definitively.
        training_cutoff = trade_date - timedelta(days=90)
        train_data = df_features[df_features['ReportDate'] < training_cutoff].copy()
        
        # 2. Train Models
        print(f"  Training on {len(train_data)} records (Pre-{training_cutoff.date()})...")
        models = train_models(train_data)
        
        # 3. Define Prediction Universe (Live at Trade Date)
        # Must have reported recently (Freshness < 120 days)
        # Must be LATEST report as of Trade Date
        
        candidates = df_features[df_features['ReportDate'] <= trade_date].copy()
        # Sort by Date and keep last per ticker
        candidates = candidates.sort_values('ReportDate').drop_duplicates('Ticker', keep='last')
        
        # Freshness Filter
        freshness_cutoff = trade_date - timedelta(days=120)
        candidates = candidates[candidates['ReportDate'] >= freshness_cutoff]

        # --- STABLE GROWTH FILTER (NEW) ---
        # Filter: > Threshold Growth in EACH of the last 3 years
        # Logic: Growth > T AND Lag4 > T AND Lag8 > T
        pre_filter_len = len(candidates)
        
        # Check T=0, T-1y, T-2y
        # Note: This will drop companies with < 3 years of history or missing data
        mask_growth = (
            (candidates['Rev_Growth_YoY'] > growth_threshold) & 
            (candidates['Rev_Growth_YoY_Lag4'] > growth_threshold) & 
            (candidates['Rev_Growth_YoY_Lag8'] > growth_threshold)
        )
        
        candidates = candidates[mask_growth]
        
        print(f"  Growth Filter: Dropped {pre_filter_len - len(candidates)} tickers (Not Stable {growth_threshold:.0%}+). Remaining: {len(candidates)}")
        # ---------------------------

        
        print(f"  Live Universe: {len(candidates)} tickers")
        print("  Counts by Category (After Filter):")
        print(candidates['Category'].value_counts())
        
        # 4. Predict and Select
        quarterly_picks = []
        
        for cat, model in models.items():
            if model is None: continue
            
            cat_candidates = candidates[candidates['Category'] == cat].copy()
            if cat_candidates.empty: continue
            
            # Predict
            probs = model.predict_proba(cat_candidates[FEATURES])[:, 1]
            cat_candidates['Probability'] = probs
            
            # Select Top 20
            top20 = cat_candidates.sort_values('Probability', ascending=False).head(20)
            quarterly_picks.append(top20)
            
        if not quarterly_picks:
            print("  WARNING: No picks found for this quarter.")
            continue
            
        portfolio = pd.concat(quarterly_picks)
        
        # 5. Measure Performance
        # Buy at Trade Date (Open/Close), Sell at Next Trade Date
        for _, row in portfolio.iterrows():
            ticker = row['Ticker']
            buy_price, buy_date = get_price_at_date(df_prices, ticker, trade_date)
            
            # If no price found near trade date, skip (maybe halted/delisted right before)
            if buy_price is None:
                continue
                
            # Sell Price
            sell_price, sell_date = get_price_at_date(df_prices, ticker, next_trade_date)
            
            # Handling Delistings/Mergers:
            # If sell_price is None at next_trade_date, find the LAST available price in the window.
            status = 'Active'
            if sell_price is None:
                # Fallback: Find last available price in the quarter
                try:
                    # Slice by ticker first
                    ticker_prices = df_prices.loc[ticker] 
                    # Filter by date range
                    subset = ticker_prices[(ticker_prices.index > trade_date) & 
                                           (ticker_prices.index < next_trade_date)]
                    
                    if not subset.empty:
                        latest = subset.iloc[-1]
                        sell_price = latest['closeadj']
                        sell_date = latest.name # Index is date
                        status = 'Delisted/MIA'
                    else:
                        sell_price = buy_price * 0.5
                        sell_date = next_trade_date
                        status = 'DataMissing'
                except KeyError:
                     sell_price = buy_price * 0.5
                     sell_date = next_trade_date
                     status = 'DataMissing'

            ret = (sell_price / buy_price) - 1.0
            
            transactions.append({
                'Quarter': trade_date,
                'Ticker': ticker,
                'Category': row['Category'],
                'ReportDate': row['ReportDate'],
                'BuyDate': buy_date,
                'BuyPrice': buy_price,
                'SellDate': sell_date,
                'SellPrice': sell_price,
                'Return': ret,
                'Status': status
            })
            
    # Save Transactions
    res_df = pd.DataFrame(transactions)
    res_df.to_csv(TRANSACTIONS_FILE, index=False)
    print(f"Saved transactions to {TRANSACTIONS_FILE}")
    
    # Calculate Summary Stats
    if not res_df.empty:
        # Group by Quarter and calculate equal-weighted return
        quarterly_returns = res_df.groupby('Quarter')['Return'].mean()
        
        # Calculate CUMSUM
        cumulative = (1 + quarterly_returns).cumprod()
        
        print("\nBACKTEST RESULTS SUMMARY:")
        print(quarterly_returns)
        print("\nCumulative Return Factor:")
        print(cumulative)
        
        quarterly_returns.to_csv(RESULTS_FILE)
        print(f"Saved summary to {RESULTS_FILE}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_mode', action='store_true', help='Run short test period')
    parser.add_argument('--growth_threshold', type=float, default=0.10, help='YoY Revenue Growth threshold (stable for 3 yrs)')
    args = parser.parse_args()
    
    run_backtest(test_mode=args.test_mode, growth_threshold=args.growth_threshold)
