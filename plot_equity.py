import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
# Set style
plt.style.use('ggplot')
plt.figure(figsize=(14, 8))

# Load data
try:
    df_trans = pd.read_csv('ml_relative_strength/data/backtest_transactions.csv')
except FileNotFoundError:
    df_trans = pd.read_csv('data/backtest_transactions.csv')

# Calculate Quarterly Returns per Category
# Group by Category, Quarter -> Mean Return
df = df_trans.groupby(['Category', 'Quarter'])['Return'].mean().reset_index()

df['Quarter'] = pd.to_datetime(df['Quarter'])

# Define colors for consistency
colors = {
    'Micro Cap': '#2ca02c', # Green
    'Small Cap': '#1f77b4', # Blue
    'Mid Cap': '#ff7f0e',   # Orange
    'Large Cap': '#d62728'  # Red
}

categories = ['Micro Cap', 'Small Cap', 'Mid Cap', 'Large Cap']

# Prepare data for plotting
plot_data = []

for cat in categories:
    cat_df = df[df['Category'] == cat].sort_values('Quarter')
    
    if cat_df.empty:
        continue
    
    # Calculate cumulative value starting at $1000
    # We insert a starting point
    start_date = cat_df['Quarter'].min() - pd.DateOffset(months=3)
    
    # Calculate cumulative multiplier
    cat_df['Multiplier'] = (1 + cat_df['Return']).cumprod()
    cat_df['Value'] = cat_df['Multiplier'] * 1000
    
    # Add start point
    start_row = pd.DataFrame({'Quarter': [start_date], 'Value': [1000], 'Category': [cat]})
    cat_final = pd.concat([start_row, cat_df[['Quarter', 'Value', 'Category']]]).reset_index(drop=True)
    
    plt.plot(cat_final['Quarter'], cat_final['Value'], label=cat, color=colors.get(cat, 'black'), linewidth=2.5)
    
    # Annotate final value
    final_val = cat_final['Value'].iloc[-1]
    last_date = cat_final['Quarter'].iloc[-1]
    plt.text(last_date + pd.DateOffset(days=20), final_val, f"${final_val:,.0f}", 
             verticalalignment='center', fontweight='bold', color=colors.get(cat, 'black'))

plt.title('10-Year Walk-Forward: Growth of $1,000 (2014-2024)', fontsize=18, pad=20)
plt.ylabel('Portfolio Value ($) - Log Scale', fontsize=14)
plt.xlabel('Year', fontsize=14)
plt.legend(fontsize=12, loc='upper left')

# Use Log Scale because Micro Cap likely dwarfs others
plt.yscale('log')
plt.gca().yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: '${:,.0f}'.format(y)))
plt.grid(True, which="minor", ls=":", alpha=0.3)
plt.grid(True, which="major", ls="-", alpha=0.6)

# Highlight Zero Return Line (1000)
plt.axhline(y=1000, color='black', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('ml_relative_strength/equity_curves.png', dpi=300)
print("Plot saved to ml_relative_strength/equity_curves.png")
