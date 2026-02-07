import pandas as pd
import numpy as np

# Load data (Path internal to Docker container)
file_path = 'ml_relative_strength/backtest_results/quarterly_performance.csv'
df = pd.read_csv(file_path)

print("| Category | Win Rate | Avg Win | Avg Loss | Win/Loss Ratio | Best Qtr | Worst Qtr | Skewness | Kurtosis |")
print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

categories = ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']

for cat in categories:
    cat_data = df[df['Category'] == cat].sort_values('Quarter')
    returns = cat_data['Return']
    
    # Win/Loss Stats
    winning_qtrs = returns[returns > 0]
    losing_qtrs = returns[returns <= 0]
    
    avg_win = winning_qtrs.mean() if not winning_qtrs.empty else 0
    avg_loss = losing_qtrs.mean() if not losing_qtrs.empty else 0
    
    win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    
    # Tail Risk
    best_qtr = returns.max()
    worst_qtr = returns.min()
    
    # Distribution shape
    skew = returns.skew()
    kurt = returns.kurtosis()
    
    win_rate = (returns > 0).mean()

    print(f"| **{cat}** | {win_rate:.0%} | {avg_win:.2%} | {avg_loss:.2%} | {win_loss_ratio:.2f}x | {best_qtr:.2%} | {worst_qtr:.2%} | {skew:.2f} | {kurt:.2f} |")

print("\n\n### Specific Stress Periods Analysis")
stress_periods = ['2018-10-01', '2020-01-01', '2022-04-01', '2022-07-01']
print("| Quarter | Category | Return |")
print("| :--- | :--- | :--- |")
for period in stress_periods:
    period_data = df[df['Quarter'] == period]
    for _, row in period_data.iterrows():
         print(f"| {row['Quarter']} | {row['Category']} | {row['Return']:.2%} |")
    print("|---|---|---|")
