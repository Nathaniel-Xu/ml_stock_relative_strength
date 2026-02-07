import pandas as pd
import os

DATA_DIR = 'data'
INPUT_FILE = os.path.join(DATA_DIR, 'quarterly_predictions_clean.csv')
OUTPUT_FILE = os.path.join(DATA_DIR, 'quarterly_predictions_top20.csv')

def process():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    print("Loading predictions...")
    df = pd.read_csv(INPUT_FILE)
    
    # ensure probability is numeric
    df['Probability'] = pd.to_numeric(df['Probability'], errors='coerce')
    
    # 1. Filter for CURRENT predictions only.
    # We define "Current" as the most recent ReportDate in the dataset.
    # Note: ReportDate is when the fiscal data was reported/filed.
    # For a production feed, we might group by Ticker and take last.
    # But usually a batch run has a cluster of recent dates.
    
    # Let's see the distribution of dates to be smart.
    print(f"Total rows: {len(df)}")
    
    # Convert ReportDate to datetime
    df['ReportDate'] = pd.to_datetime(df['ReportDate'])
    
    # Get the latest date
    max_date = df['ReportDate'].max()
    print(f"Most recent ReportDate: {max_date}")
    
    # Filter for stocks reporting in the last 6 months (generous window for "current" active predictions)
    # Ideally, we want the "latest available prediction per ticker".
    # So lets Sort by Date and drop duplicates keeping last.
    
    df_latest = df.sort_values('ReportDate').drop_duplicates('Ticker', keep='last')
    
    # FRESHNESS FILTER: Exclude "Zombie" tickers with stale data > 120 days old
    # This removes bankrupt companies (e.g., 'Q' stocks) that haven't filed in years
    cutoff_date = max_date - pd.Timedelta(days=120)
    print(f"Applying Freshness Filter: Removing reports older than {cutoff_date.date()}")
    
    original_count = len(df_latest)
    df_latest = df_latest[df_latest['ReportDate'] >= cutoff_date]
    removed_count = original_count - len(df_latest)
    
    print(f"Unique Tickers (Latest Prediction): {len(df_latest)} (Removed {removed_count} stale tickers)")
    
    # 2. Filter for "Investable" subsets if needed (already handled by category)
    
    # 3. Top 20 per Category
    top_picks = []
    
    categories = ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']
    
    for cat in categories:
        cat_df = df_latest[df_latest['Category'] == cat].copy()
        
        # Sort by Probability Descending
        cat_df = cat_df.sort_values('Probability', ascending=False)
        
        # Take Top 20
        top20 = cat_df.head(20)
        top_picks.append(top20)
        
        print(f"\n[{cat.upper()}] Best Score: {cat_df['Probability'].max():.4f}")
        print(top20[['Ticker', 'Probability', 'Sector']].to_string(index=False))

    final_df = pd.concat(top_picks)
    
    # Save
    final_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved Top 20 per category to {OUTPUT_FILE}")

if __name__ == '__main__':
    process()
