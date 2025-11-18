import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
import warnings
warnings.filterwarnings('ignore')

# Load the three datasets
hindunilvr = pd.read_csv('HINDUNILVR.csv')
britannia = pd.read_csv('BRITANNIA.csv')
nestleind = pd.read_csv('NESTLEIND.csv')

# Parse Date as timezone naive date
hindunilvr['Date'] = pd.to_datetime(hindunilvr['Date']).dt.tz_localize(None)
britannia['Date'] = pd.to_datetime(britannia['Date']).dt.tz_localize(None)
nestleind['Date'] = pd.to_datetime(nestleind['Date']).dt.tz_localize(None)

# Extract relevant columns
hindunilvr = hindunilvr[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
britannia = britannia[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
nestleind = nestleind[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

# Find common dates across all three datasets
common_dates = set(hindunilvr['Date']).intersection(set(britannia['Date'])).intersection(set(nestleind['Date']))
common_dates = sorted(list(common_dates))

# Filter to common dates and sort by Date ascending
hindunilvr = hindunilvr[hindunilvr['Date'].isin(common_dates)].sort_values('Date').reset_index(drop=True)
britannia = britannia[britannia['Date'].isin(common_dates)].sort_values('Date').reset_index(drop=True)
nestleind = nestleind[nestleind['Date'].isin(common_dates)].sort_values('Date').reset_index(drop=True)

# Create unified structure indexed by Date
unified = pd.DataFrame({
    'Date': hindunilvr['Date'],
    'Close_HINDUNILVR': hindunilvr['Close'].values,
    'Close_BRITANNIA': britannia['Close'].values,
    'Close_NESTLEIND': nestleind['Close'].values
})
unified = unified.set_index('Date')

print(f"Number of common dates: {len(unified)}")
print(f"Date range: {unified.index.min()} to {unified.index.max()}")
print()

# =============================================================================
# 1. Greatest positive daily return for HINDUNILVR
# =============================================================================
# Daily percentage return = ((current - previous) / previous) * 100
returns_hindunilvr = ((unified['Close_HINDUNILVR'] - unified['Close_HINDUNILVR'].shift(1)) /
                       unified['Close_HINDUNILVR'].shift(1)) * 100
returns_hindunilvr = returns_hindunilvr.dropna()

greatest_positive_return = returns_hindunilvr.max()
print(f"1. Greatest positive daily return for HINDUNILVR: {greatest_positive_return:.4f}")

# =============================================================================
# 2. Mean of 7-day rolling average for BRITANNIA
# =============================================================================
rolling_avg_britannia = unified['Close_BRITANNIA'].rolling(window=7).mean()
rolling_avg_britannia = rolling_avg_britannia.dropna()

mean_rolling_avg = rolling_avg_britannia.mean()
print(f"2. Mean of 7-day rolling averages for BRITANNIA: {mean_rolling_avg:.4f}")

# =============================================================================
# 3. SARIMAX model for NESTLEIND with HINDUNILVR as exog
# =============================================================================
endog = unified['Close_NESTLEIND']
exog = unified['Close_HINDUNILVR']

# Fit SARIMAX model with specified parameters
model = SARIMAX(
    endog=endog,
    exog=exog,
    order=(1, 1, 1),
    seasonal_order=(0, 0, 0, 0),
    trend='c',
    enforce_stationarity=True,
    enforce_invertibility=True,
    missing='none'  # No missing value imputation
)
results = model.fit(disp=False)

# One day ahead forecast using final observed HINDUNILVR value as exog
final_exog = unified['Close_HINDUNILVR'].iloc[-1]
forecast = results.forecast(steps=1, exog=[[final_exog]])
forecasted_value = forecast.iloc[0]
print(f"3. Forecasted Close_NESTLEIND (1-day ahead): {forecasted_value:.4f}")

# =============================================================================
# 4. Markov Switching model for BRITANNIA returns
# =============================================================================
# Calculate percentage returns for BRITANNIA
returns_britannia = ((unified['Close_BRITANNIA'] - unified['Close_BRITANNIA'].shift(1)) /
                      unified['Close_BRITANNIA'].shift(1)) * 100
returns_britannia = returns_britannia.dropna()

# Fit Markov Switching model with 2 regimes
ms_model = MarkovRegression(
    endog=returns_britannia,
    k_regimes=2,
    trend='c',
    switching_variance=True,
    switching_trend=True  # switching mean (constant)
)
ms_results = ms_model.fit(disp=False)

# Extract smoothed probability of second regime (index 1) on final date
smoothed_probs = ms_results.smoothed_marginal_probabilities
final_date_prob_regime2 = smoothed_probs[1].iloc[-1]
print(f"4. Smoothed probability of regime 2 on final date: {final_date_prob_regime2:.4f}")

# =============================================================================
# 5. Line chart of all three closing prices
# =============================================================================
plt.figure(figsize=(14, 7))
plt.plot(unified.index, unified['Close_HINDUNILVR'], label='Close_HINDUNILVR', linewidth=1)
plt.plot(unified.index, unified['Close_BRITANNIA'], label='Close_BRITANNIA', linewidth=1)
plt.plot(unified.index, unified['Close_NESTLEIND'], label='Close_NESTLEIND', linewidth=1)
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.title('Joint Movement of Closing Prices')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('closing_prices_chart.png', dpi=150)
plt.close()
print("5. Line chart saved as 'closing_prices_chart.png'")

# =============================================================================
# 6. Population standard deviation comparison
# =============================================================================
# Calculate percentage returns for all three assets
returns_nestleind = ((unified['Close_NESTLEIND'] - unified['Close_NESTLEIND'].shift(1)) /
                      unified['Close_NESTLEIND'].shift(1)) * 100
returns_nestleind = returns_nestleind.dropna()

# Align all return series (they should already be aligned after dropping first NaN)
# Use ddof=0 for population standard deviation
std_hindunilvr = returns_hindunilvr.std(ddof=0)
std_britannia = returns_britannia.std(ddof=0)
std_nestleind = returns_nestleind.std(ddof=0)

print()
print(f"Population standard deviations:")
print(f"  HINDUNILVR: {std_hindunilvr:.6f}")
print(f"  BRITANNIA: {std_britannia:.6f}")
print(f"  NESTLEIND: {std_nestleind:.6f}")

# Report 1 if HINDUNILVR has lowest, otherwise 0
if std_hindunilvr < std_britannia and std_hindunilvr < std_nestleind:
    result = 1
else:
    result = 0

print(f"6. HINDUNILVR has lowest population std dev? Report: {result}")

print()
print("=" * 60)
print("SUMMARY OF REPORTED VALUES:")
print("=" * 60)
print(f"Greatest positive daily return (HINDUNILVR): {greatest_positive_return:.4f}")
print(f"Mean of 7-day rolling averages (BRITANNIA): {mean_rolling_avg:.4f}")
print(f"Forecasted Close_NESTLEIND (1-day ahead): {forecasted_value:.4f}")
print(f"Smoothed probability regime 2 (final date): {final_date_prob_regime2:.4f}")
print(f"HINDUNILVR lowest std dev indicator: {result}")
