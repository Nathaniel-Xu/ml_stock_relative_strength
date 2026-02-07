import pandas as pd
import numpy as np
import os

DATA_DIR = 'ml_relative_strength/data'

def compute_quarterly_features():
    print("Loading Sharadar Data...")
    
    # 1. Load SF1 (Fundamentals)
    print("Loading SF1 (Fundamentals)...")
    # Filter for ARQ (As Reported Quarterly) to ensure point-in-time history
    sf1 = pd.read_parquet(os.path.join(DATA_DIR, 'sharadar_sf1.parquet'))
    
    # Inspect columns to adapt (Dynamic check)
    print(f"SF1 Columns: {sf1.columns.tolist()[:10]} ...")
    
    sf1 = sf1[sf1['dimension'] == 'ARQ'].copy()
    
    # Use 'datekey' as ReportDate (Filing Date) to avoid look-ahead bias
    sf1 = sf1.rename(columns={'datekey': 'ReportDate'})
    sf1['ReportDate'] = pd.to_datetime(sf1['ReportDate'])
    
    # 2. Load Tickers (Metadata for Sector)
    tickers = pd.read_parquet(os.path.join(DATA_DIR, 'sharadar_tickers.parquet'))
    tickers = tickers[['ticker', 'sector', 'name', 'isdelisted']]  # Keep useful cols
    
    # Merge Sector info
    sf1 = sf1.merge(tickers, left_on='ticker', right_on='ticker', how='left')
    sf1['sector'] = sf1['sector'].fillna('Unknown')
    
    print(f"Loaded {len(sf1)} quarterly records.")
    
    # 3. Load SEP (Prices) for Target Generation
    # We only need efficient columns
    sep = pd.read_parquet(os.path.join(DATA_DIR, 'sharadar_sep.parquet'), columns=['ticker', 'date', 'closeadj'])
    sep['date'] = pd.to_datetime(sep['date'])
    sep = sep.sort_values(['date', 'ticker'])
    
    # 4. Feature Engineering (using SF1 columns)
    # Mappings:
    # Revenue: revenue
    # Net Income: netinc
    # Equity: equity
    # Debt: debt
    # Cash Flow: ncfo - capex
    # Gross Profit: gp
    # Market Cap: marketcap (at filing date)
    
    df = sf1.copy()
    
    # Ratios
    # Avoid division by zero with safety checks
    
    # Yields (Value)
    # Earnings Yield = Net Income / Market Cap
    df['EarningsYield'] = df['netinc'] / (df['marketcap'] * 1e6 + 1) # marketcap in millions usually? Sharadar docs say USD (raw) or Millions? 
    # Sharadar SF1 units: "All figures are in USD", but check scale. usually raw. 
    # Actually most implementations show SF1 is raw. BUT marketcap might be Millions?
    # Let's check a sample later or standardise. 
    # Actually, EarningsYield = EPS / Price is safer index-independent.
    # SF1 has 'price' (at filing).
    
    # Let's rely on ratios from raw columns to be safe.
    # Note: Sharadar SF1 'marketcap' is usually in Millions. 'revenue' is in USD (Raw)?
    # Wait, usually SF1 is ENTIRELY in one unit. 
    # Let's assume consistent units for Numerator/Denominator so the Ratio is unitless.
    
    # Features (Modern Buffett Pillars)
    
    # 1. Earnings Yield
    # df['price'] is price at datekey. 
    # df['eps'] is not always there (we gathered 'netinc', 'shareswa').
    # Earnings Yield = (Net Inc) / Market Cap
    # To be safe on units, let's use Per Share if available or infer.
    # Logic: If netinc and marketcap are same scale, ratio works.
    # If marketcap is missing, use price * shareswa.
    
    df['MarketCap_Est'] = df['price'] * df['shareswa']
    # Fallback to provided marketcap if good
    df['Mvc'] = df['marketcap'].fillna(df['MarketCap_Est'])
    
    # Force float
    cols_numeric = ['netinc', 'revenue', 'equity', 'debt', 'ncfo', 'capex', 'gp']
    for c in cols_numeric:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        
    df['EarningsYield'] = df['netinc'] / df['Mvc']
    
    # 2. FCF Yield
    # FCF = NCFO - Capex
    # Capex in Sharadar is often negative? Or positive?
    # Standard: check if capex < 0. usually it is reported as use of cash (negative).
    # But let's assume we subtract the MAGNITUDE of capex.
    # FCF = NCFO - abs(Capex)
    df['FCF'] = df['ncfo'] - df['capex'].abs()
    df['FCF_Yield'] = df['FCF'] / df['Mvc']
    
    # 3. ROE (Return on Equity)
    df['ROE'] = df['netinc'] / df['equity']
    
    # 4. Debt to Equity (Safety)
    df['DebtToEquity'] = df['debt'] / df['equity']
    
    # 5. Revenue Growth (QoQ)
    # Sort by Ticker, Date
    df = df.sort_values(['ticker', 'ReportDate'])
    df['Rev_Lag1'] = df.groupby('ticker')['revenue'].shift(1)
    df['Rev_Growth_QoQ'] = (df['revenue'] / df['Rev_Lag1']) - 1.0
    
    # 5b. Revenue Growth (YoY) - Stable Growth Filter
    df['Rev_Lag4'] = df.groupby('ticker')['revenue'].shift(4)
    df['Rev_Growth_YoY'] = (df['revenue'] / df['Rev_Lag4']) - 1.0

    # Historical Growth (for stability check)
    # We need to know if growth was > 10% 1 year ago and 2 years ago
    df['Rev_Growth_YoY_Lag4'] = df.groupby('ticker')['Rev_Growth_YoY'].shift(4)
    df['Rev_Growth_YoY_Lag8'] = df.groupby('ticker')['Rev_Growth_YoY'].shift(8)
    
    # 6. Gross Margin (Moat)
    df['GrossMargin'] = df['gp'] / df['revenue']
    
    # 7. Asset Turnover (Efficiency)
    # assetturnover = revenue / assets
    # Check if assets is present (it was in our load list before, now we have all)
    df['AssetTurnover'] = df['revenue'] / df['assets']

    # 8. Buyback Yield (Shareholder Value)
    # Change in Shares Outstanding (YoY)
    # Negative growth = Buybacks
    df['Shares_Lag4'] = df.groupby('ticker')['shareswa'].shift(4)
    # BuybackYield = - (Shares_t / Shares_t-4 - 1)
    # Higher is better (positive yield)
    df['BuybackYield'] = - ( (df['shareswa'] / df['Shares_Lag4']) - 1.0 )
    # Cap outliers
    df['BuybackYield'] = df['BuybackYield'].clip(-0.5, 0.5)

    # --- MERGING EXTENDED DATASETS (SF2, SF3) ---
    
    # SF2: Insiders
    sf2_path = os.path.join(DATA_DIR, 'sharadar_sf2.parquet')
    if os.path.exists(sf2_path):
        print("Processing SF2 (Insiders)...")
        # Load and process in a separate function to keep clean, but inline is fine for now
        sf2 = pd.read_parquet(sf2_path, columns=['ticker', 'transactiondate', 'transactioncode', 'transactionvalue', 'isdirector', 'isofficer'])
        
        # Filter: Open Market Purchases/Sales by Directors/Officers
        sf2 = sf2[sf2['transactioncode'].isin(['P', 'S'])]
        sf2 = sf2[(sf2['isdirector'] == 'Y') | (sf2['isofficer'] == 'Y')]
        
        # Net Value
        sf2['NetValue'] = np.where(sf2['transactioncode'] == 'P', sf2['transactionvalue'], -sf2['transactionvalue'])
        
        # Aggregate by Ticker-Date
        insider_daily = sf2.groupby(['ticker', 'transactiondate'])['NetValue'].sum().reset_index()
        insider_daily['transactiondate'] = pd.to_datetime(insider_daily['transactiondate'])
        
        # Cumulative Sum for window interactions
        insider_daily = insider_daily.sort_values(['ticker', 'transactiondate'])
        insider_daily['CumNetValue'] = insider_daily.groupby('ticker')['NetValue'].cumsum()
        
        # Merge to df (ReportDate)
        # We want the change in CumNetValue over the last 90 days relative to ReportDate
        # Lookback Date
        df['LookbackDate_90'] = df['ReportDate'] - pd.Timedelta(days=90)
        
        # Merge Asof to get CumNetValue at ReportDate (t0) and LookbackDate (t-90)
        
        # T0
        df = df.sort_values('ReportDate')
        insider_daily = insider_daily.sort_values('transactiondate')
        
        df = pd.merge_asof(
            df, 
            insider_daily[['ticker', 'transactiondate', 'CumNetValue']],
            left_on='ReportDate',
            right_on='transactiondate',
            by='ticker',
            direction='backward'
        ).rename(columns={'CumNetValue': 'Insider_Cum_T0'})
        
        # T-90
        df = pd.merge_asof(
            df,
            insider_daily[['ticker', 'transactiondate', 'CumNetValue']],
            left_on='LookbackDate_90',
            right_on='transactiondate',
            by='ticker',
            direction='backward'
        ).rename(columns={'CumNetValue': 'Insider_Cum_T90'})
        
        # Insider Net Buying (90D)
        df['Insider_Net_90D'] = df['Insider_Cum_T0'].fillna(0) - df['Insider_Cum_T90'].fillna(0)
        
        # Normalize by Market Cap?
        df['Insider_Buy_Rel_MC'] = df['Insider_Net_90D'] / df['Mvc']
        
    else:
        print("SF2 not found. Skipping Insider features.")
        df['Insider_Buy_Rel_MC'] = 0.0

    # SF3: Institutional
    sf3_path = os.path.join(DATA_DIR, 'sharadar_sf3.parquet')
    if os.path.exists(sf3_path):
        print("Processing SF3 (Institutions)...")
        # SF3 is Ticker | Date | Investor | Units
        # Just getting total Inst Ownership check
        sf3 = pd.read_parquet(sf3_path, columns=['ticker', 'calendardate', 'units'])
        
        # Aggregate by Ticker-Date
        inst_agg = sf3.groupby(['ticker', 'calendardate'])['units'].sum().reset_index()
        inst_agg = inst_agg.rename(columns={'units': 'Inst_Shares', 'calendardate': 'Inst_Date'})
        inst_agg['Inst_Date'] = pd.to_datetime(inst_agg['Inst_Date'])
        
        # KEY FIX: Sort strictly by Inst_Date first for merge_asof requirements
        inst_agg = inst_agg.sort_values(['Inst_Date']) 

        
        # Calculate Change QoQ in the Agg table first
        inst_agg['Inst_Shares_Lag'] = inst_agg.groupby('ticker')['Inst_Shares'].shift(1)
        inst_agg['Inst_Flow_Pct'] = (inst_agg['Inst_Shares'] - inst_agg['Inst_Shares_Lag']) / (inst_agg['Inst_Shares_Lag'] + 1)
        
        # Merge to Main DB
        # Use ReportDate vs Inst_Date
        # Usually Inst_Date is Quarter End (Mar 31). Report Date is May 15.
        # So we want the LATEST available Inst data at Report Date.
        
        # KEY FIX for 'right keys must be sorted'
        # 1. Ensure Right side is sorted by key
        inst_agg = inst_agg.sort_values('Inst_Date')
        inst_agg = inst_agg.dropna(subset=['Inst_Date'])
        
        # 2. Ensure Left side is sorted by key
        df = df.sort_values('ReportDate')
        
        print(f"DEBUG: Left Sorted? {df['ReportDate'].is_monotonic_increasing}")
        print(f"DEBUG: Right Sorted? {inst_agg['Inst_Date'].is_monotonic_increasing}")

        df = pd.merge_asof(
            df,
            inst_agg[['ticker', 'Inst_Date', 'Inst_Flow_Pct']],
            left_on='ReportDate',
            right_on='Inst_Date',
            by='ticker',
            direction='backward',
            tolerance=pd.Timedelta(days=90)
        )
    else:
        print("SF3 not found. Skipping Institutional features.")
        df['Inst_Flow_Pct'] = 0.0
    
    # 5. Target Generation (Future Returns)
    # We want return from ReportDate -> ReportDate + 3 Months (approx 90 days)
    # Methodology: 
    # - Find Price at ReportDate (P0) -> We have df['price'] (Price at Filing), but verify with SEP?
    #   Let's use SEP closeadj at ReportDate to be consistent with Future Price from SEP.
    # - Find Price at ReportDate + 90 (P1)
    
    # Prep for merge_asof
    # Prices must be sorted by date
    sep = sep.sort_values('date')
    df = df.sort_values('ReportDate')
    
    print("merging prices for target generation...")
    
    # Merge P0 (Price at Report Date)
    # merge_asof: nearest backward
    df_merged = pd.merge_asof(
        df,
        sep[['date', 'ticker', 'closeadj']],
        left_on='ReportDate',
        right_on='date',
        by='ticker',
        direction='backward',
        tolerance=pd.Timedelta(days=7)
    )
    df_merged = df_merged.rename(columns={'closeadj': 'Price_P0'})
    
    # Target Date
    df_merged['TargetDate'] = df_merged['ReportDate'] + pd.Timedelta(days=90)
    
    # Merge P1 (Price at Target Date)
    df_final = pd.merge_asof(
        df_merged,
        sep[['date', 'ticker', 'closeadj']],
        left_on='TargetDate',
        right_on='date',
        by='ticker',
        direction='backward',
        tolerance=pd.Timedelta(days=14) # Allow some slack
    )
    df_final = df_final.rename(columns={'closeadj': 'Price_P1'})
    
    # Compute Return
    df_final['Ret_90D'] = (df_final['Price_P1'] / df_final['Price_P0']) - 1.0
    
    # Filter valid rows (must have Price_P0)
    df_final = df_final.dropna(subset=['Price_P0'])
    
    # Split: Train vs Predict
    # Predict set = Rows where Ret_90D is NaN (because date is too recent) AND ReportDate is recent
    max_date = sep['date'].max()
    is_recent = df_final['ReportDate'] > (max_date - pd.Timedelta(days=90))
    
    # 6. Normalization (Sector Relative)
    # Same logic as before: Z-Score within (Month, Sector)
    
    print("Normalizing features by sector...")
    cols_to_norm = [
        'EarningsYield', 'ROE', 'DebtToEquity', 'FCF_Yield', 'Rev_Growth_QoQ', 'GrossMargin',
        'AssetTurnover', 'BuybackYield', 'Insider_Buy_Rel_MC', 'Inst_Flow_Pct', 
        'Rev_Growth_YoY', 'Rev_Growth_YoY_Lag4', 'Rev_Growth_YoY_Lag8'
    ]
    
    # Handle Infs
    for c in cols_to_norm:
        df_final[c] = df_final[c].replace([np.inf, -np.inf], np.nan)
    
    # Create ReportMonth for grouping
    df_final['ReportMonth'] = df_final['ReportDate'].dt.to_period('M')
    
    # Z-Score
    for c in cols_to_norm:
        # Group by [Month, Sector]
        # Using transform for efficiency
        # We need to handle cases with few samples in a sector-month
        grouped = df_final.groupby(['ReportMonth', 'sector'])[c]
        mean = grouped.transform('mean')
        std = grouped.transform('std')
        
        df_final[f'{c}_Rel'] = (df_final[c] - mean) / (std + 1e-6)
        
        # Fill NaN relative scores with 0 (neutral) if sector data missing
        df_final[f'{c}_Rel'] = df_final[f'{c}_Rel'].fillna(0.0)
        
    # 7. Create Binary Target
    # Top Quartile within Month
    # Filter to cases where we have return
    mask_has_ret = df_final['Ret_90D'].notna()
    
    df_final.loc[mask_has_ret, 'Quartile'] = df_final.loc[mask_has_ret].groupby('ReportMonth')['Ret_90D'].transform(
        lambda x: pd.qcut(x, 4, labels=False, duplicates='drop') if len(x) > 20 else np.nan
    )
    
    df_final['Target'] = (df_final['Quartile'] == 3).astype(float)
    # Set Target to NaN where Ret_90D is NaN
    df_final.loc[~mask_has_ret, 'Target'] = np.nan
    
    # Cleanup Columns
    # Rename 'ticker' -> 'Ticker' to match train script expectation
    df_final = df_final.rename(columns={'ticker': 'Ticker', 'sector': 'Sector'})
    
    # Save
    out_path = os.path.join(DATA_DIR, 'quarterly_features.parquet')
    df_final.to_parquet(out_path)
    
    print(f"Success. Saved {len(df_final)} rows to {out_path}")
    print("Sample Tickers:", df_final['Ticker'].unique()[:10])
    
if __name__ == '__main__':
    compute_quarterly_features()
