import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

DATA_FILE = 'ml_relative_strength/data/backtest_results.csv'
OUTPUT_IMG = 'ml_relative_strength/data/backtest_chart.png'

def analyze():
    print("Reading results...")
    # The file has no header if I recall correctly from the print output?
    # Wait, the previous print output show "Quarter... Return".
    # Let's inspect the file content format first.
    # Assuming CSV with index 'Quarter' and column 'Return'.
    try:
        df = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # Check if header exists
    if 'Return' not in df.columns:
        # Maybe it was saved as a Series without header?
        # The script did: quarterly_returns.to_csv(RESULTS_FILE)
        # A Series to_csv usually includes header of the index name and the series name (if set).
        # We'll see.
        pass
    
    returns = df.iloc[:, 0] # First column is returns
    
    # Cumulative
    cumulative = (1 + returns).cumprod()
    
    # Metrics
    n_years = (returns.index[-1] - returns.index[0]).days / 365.25
    total_ret = cumulative.iloc[-1]
    cagr = (total_ret ** (1/n_years)) - 1
    
    # Quarterly Sharpe (assuming 0 risk free for simplicity or 4% annual = 1% quarterly)
    rf_quarterly = 0.01
    excess_ret = returns - rf_quarterly
    sharpe = (excess_ret.mean() / returns.std()) * np.sqrt(4)
    
    # Max Drawdown
    rolling_max = cumulative.cummax()
    drawdown = (cumulative / rolling_max) - 1
    max_dd = drawdown.min()
    
    print(f"Total Return: {total_ret:.2f}x")
    print(f"CAGR: {cagr*100:.2f}%")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Max Drawdown: {max_dd*100:.2f}%")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(cumulative.index, cumulative.values, label='Strategy')
    plt.title(f'Modern Buffett Model Backtest (2014-2024)\nCAGR: {cagr*100:.1f}% | Sharpe: {sharpe:.2f}')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return (Growth of $1)')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG)
    print(f"Saved chart to {OUTPUT_IMG}")

if __name__ == '__main__':
    analyze()
