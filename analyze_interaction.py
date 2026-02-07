import pandas as pd
import numpy as np

# Load data
try:
    df = pd.read_csv('ml_relative_strength/quarterly_performance.csv')
except FileNotFoundError:
    df = pd.read_csv('backtest_results/quarterly_performance.csv')

df['Quarter'] = pd.to_datetime(df['Quarter'])
df['Year'] = df['Quarter'].dt.year

# Helper to calculate total return from a series of quarterly returns
def calc_total_return(series):
    return (1 + series).prod() - 1

# Helper to calculate CAGR
def calc_cagr(series, years):
    total_ret = calc_total_return(series)
    return (1 + total_ret) ** (1/years) - 1

categories = ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']
regimes = {
    'Full Period (2014-2024)': (2014, 2024),
    'Pre-Boom (2014-2018)': (2014, 2018),
    'The "Gold Rush" (2019-2021)': (2019, 2021),
    'Post-Bubble (2022-2024)': (2022, 2024)
}

results = []

for cat in categories:
    cat_df = df[df['Category'] == cat]
    
    row = {'Category': cat}
    
    # Yearly Returns
    yearly_rets = cat_df.groupby('Year')['Return'].apply(calc_total_return)
    
    # Regime Analysis
    for regime_name, (start_year, end_year) in regimes.items():
        # Filter for years (inclusive)
        mask = (cat_df['Year'] >= start_year) & (cat_df['Year'] <= end_year)
        regime_data = cat_df[mask]
        
        if len(regime_data) == 0:
            cagr = 0
            tot = 0
        else:
            # Approximate years for CAGR (quarters / 4)
            n_years = len(regime_data) / 4.0
            cagr = calc_cagr(regime_data['Return'], n_years)
            tot = calc_total_return(regime_data['Return'])
            
        row[f'{regime_name} CAGR'] = cagr
        row[f'{regime_name} Total'] = tot

    results.append(row)

results_df = pd.DataFrame(results)

# Formatting for display
display_cols = ['Category', 'Pre-Boom (2014-2018) CAGR', 'The "Gold Rush" (2019-2021) CAGR', 'Post-Bubble (2022-2024) CAGR', 'Full Period (2014-2024) CAGR']
print("\n=== REGIME ANALYSIS (CAGR) ===")
print(results_df[display_cols].to_markdown(index=False, floatfmt=".1%"))

# Annual Returns Table for Micro Cap specifically to see the "Gold Rush" interaction
print("\n=== MICRO CAP ANNUAL RETURNS ===")
micro_yearly = df[df['Category'] == 'Micro Cap'].groupby('Year')['Return'].apply(calc_total_return)
print(micro_yearly.to_markdown(floatfmt=".1%"))

# Comparative Annual Returns
print("\n=== COMPARATIVE ANNUAL RETURNS ===")
pivot_yearly = df.groupby(['Year', 'Category'])['Return'].apply(calc_total_return).unstack()
print(pivot_yearly[['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']].to_markdown(floatfmt=".1%"))
