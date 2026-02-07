import pandas as pd
import numpy as np
import os

# Load data (Path internal to Docker container)
# We assume we run this from /workspace
file_path = 'ml_relative_strength/backtest_results/quarterly_performance.csv'

if not os.path.exists(file_path):
    print(f"Error: File not found at {file_path}")
    exit(1)

df = pd.read_csv(file_path)

# Constants
START_CAPITAL = 20000
RISK_FREE_RATE_ANNUAL = 0.03 # Assuming 3% risk free rate for Sharpe
RISK_FREE_RATE_QUARTERLY = (1 + RISK_FREE_RATE_ANNUAL)**(1/4) - 1

def max_drawdown(equity_curve):
    # Ensure equity curve is increasing in time
    # equity_curve should be series of capital values
    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    return drawdown.min()

print("| Category | Total Return | CAGR | Volatility (Ann.) | Sharpe Ratio | Max Drawdown | Winning Qtrs |")
print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

categories = df['Category'].unique()

for cat in ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']: # Order matters
    if cat not in categories: continue
    
    cat_data = df[df['Category'] == cat].sort_values('Quarter')
    
    # Capital
    end_capital = cat_data['Capital'].iloc[-1]
    
    # Total Return
    total_return = (end_capital - START_CAPITAL) / START_CAPITAL
    
    # CAGR (10 years)
    years = 10
    cagr = (end_capital / START_CAPITAL) ** (1/years) - 1
    
    # Returns statistics
    returns = cat_data['Return']
    
    # Volatility (Annualized)
    volatility_ann = returns.std() * np.sqrt(4)
    
    # Sharpe Ratio (Annualized)
    # Excess return
    excess_returns = returns - RISK_FREE_RATE_QUARTERLY
    sharpe = (excess_returns.mean() / returns.std()) * np.sqrt(4)
    
    # Max Drawdown
    mdd = max_drawdown(cat_data['Capital'])
    
    # Winning Quarters
    win_rate = (returns > 0).mean()
    
    print(f"| **{cat}** | {total_return:.2%} | {cagr:.2%} | {volatility_ann:.2%} | {sharpe:.2f} | {mdd:.2%} | {win_rate:.0%} |")
