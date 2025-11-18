import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set random seed
np.random.seed(0)

print("=" * 60)
print("FINANCIAL ANALYSIS - FOOD STOCKS")
print("=" * 60)

# =============================================================================
# 1. Load and Align Data
# =============================================================================
print("\n1. Loading and aligning datasets...")

# Load datasets
hindunilvr = pd.read_csv('HINDUNILVR.csv')
britannia = pd.read_csv('BRITANNIA.csv')
nestleind = pd.read_csv('NESTLEIND.csv')

# Parse dates as timezone naive
hindunilvr['Date'] = pd.to_datetime(hindunilvr['Date']).dt.tz_localize(None)
britannia['Date'] = pd.to_datetime(britannia['Date']).dt.tz_localize(None)
nestleind['Date'] = pd.to_datetime(nestleind['Date']).dt.tz_localize(None)

# Find common dates
common_dates = set(hindunilvr['Date']).intersection(
    set(britannia['Date'])).intersection(
    set(nestleind['Date']))

print(f"   Common dates found: {len(common_dates)}")

# Filter to common dates and sort
hindunilvr = hindunilvr[hindunilvr['Date'].isin(common_dates)].sort_values('Date').reset_index(drop=True)
britannia = britannia[britannia['Date'].isin(common_dates)].sort_values('Date').reset_index(drop=True)
nestleind = nestleind[nestleind['Date'].isin(common_dates)].sort_values('Date').reset_index(drop=True)

# Create unified structure
unified = pd.DataFrame({
    'Date': hindunilvr['Date'],
    'Close_HINDUNILVR': hindunilvr['Close'].values,
    'Close_BRITANNIA': britannia['Close'].values,
    'Close_NESTLEIND': nestleind['Close'].values
})
unified = unified.set_index('Date')

print(f"   Unified structure shape: {unified.shape}")
print(f"   Date range: {unified.index.min()} to {unified.index.max()}")

# =============================================================================
# 2. Daily Percentage Returns for HINDUNILVR
# =============================================================================
print("\n2. Calculating daily percentage returns for HINDUNILVR...")

returns_hindunilvr = ((unified['Close_HINDUNILVR'] - unified['Close_HINDUNILVR'].shift(1)) /
                       unified['Close_HINDUNILVR'].shift(1)) * 100
returns_hindunilvr = returns_hindunilvr.dropna()

max_positive_return = returns_hindunilvr.max()
print(f"\n   REPORT: Greatest positive daily return for HINDUNILVR: {max_positive_return:.4f}")

# =============================================================================
# 3. Seven-Day Rolling Average for BRITANNIA
# =============================================================================
print("\n3. Calculating 7-day rolling average for BRITANNIA...")

rolling_avg_britannia = unified['Close_BRITANNIA'].rolling(window=7).mean()
rolling_avg_britannia = rolling_avg_britannia.dropna()

mean_rolling_avg = rolling_avg_britannia.mean()
print(f"\n   REPORT: Arithmetic mean of 7-day rolling average: {mean_rolling_avg:.4f}")

# =============================================================================
# 4. Bayesian Hierarchical Regression with Gibbs Sampler
# =============================================================================
print("\n4. Implementing Bayesian hierarchical regression with Gibbs sampler...")

# Prepare data
n = len(unified)
date_index = np.arange(1, n + 1)  # Integer positions starting at 1

y_data = {
    'HINDUNILVR': unified['Close_HINDUNILVR'].values,
    'BRITANNIA': unified['Close_BRITANNIA'].values,
    'NESTLEIND': unified['Close_NESTLEIND'].values
}

stocks = ['HINDUNILVR', 'BRITANNIA', 'NESTLEIND']
n_stocks = len(stocks)

# Gibbs sampler parameters
np.random.seed(0)
n_iterations = 4000
burn_in = 1000

# Hyperprior parameters
mu_0 = 0  # Prior mean for hyper means
var_0 = 10000  # Prior variance for hyper means
a_hyper = 2  # Shape for inverse gamma (hyper variances)
b_hyper = 1  # Scale for inverse gamma (hyper variances)
a_error = 2  # Shape for inverse gamma (error variances)
b_error = 1  # Scale for inverse gamma (error variances)

# Initialize parameters
mu_beta0 = 0  # Hyper mean for intercepts
mu_beta1 = 0  # Hyper mean for slopes
sigma2_beta0 = 1  # Hyper variance for intercepts
sigma2_beta1 = 1  # Hyper variance for slopes

beta0 = {stock: 0.0 for stock in stocks}
beta1 = {stock: 0.0 for stock in stocks}
sigma2 = {stock: 1.0 for stock in stocks}

# Storage for posterior samples
samples_mu_beta0 = []
samples_mu_beta1 = []
samples_sigma2_beta0 = []
samples_sigma2_beta1 = []
samples_beta0 = {stock: [] for stock in stocks}
samples_beta1 = {stock: [] for stock in stocks}
samples_sigma2 = {stock: [] for stock in stocks}

# Design matrix
X = np.column_stack([np.ones(n), date_index])

# Gibbs sampler
for iteration in range(n_iterations):
    # Sample stock-specific parameters
    for stock in stocks:
        y = y_data[stock]

        # Sample beta0 and beta1 jointly
        # Posterior for beta given hyper parameters
        prior_mean = np.array([mu_beta0, mu_beta1])
        prior_cov = np.diag([sigma2_beta0, sigma2_beta1])

        # Likelihood precision
        likelihood_precision = (X.T @ X) / sigma2[stock]
        prior_precision = np.linalg.inv(prior_cov)

        # Posterior precision and covariance
        post_precision = prior_precision + likelihood_precision
        post_cov = np.linalg.inv(post_precision)

        # Posterior mean
        post_mean = post_cov @ (prior_precision @ prior_mean + (X.T @ y) / sigma2[stock])

        # Sample beta
        beta_sample = np.random.multivariate_normal(post_mean, post_cov)
        beta0[stock] = beta_sample[0]
        beta1[stock] = beta_sample[1]

        # Sample sigma2 (error variance)
        residuals = y - X @ beta_sample
        a_post = a_error + n / 2
        b_post = b_error + np.sum(residuals**2) / 2
        sigma2[stock] = 1 / np.random.gamma(a_post, 1 / b_post)

    # Sample hyper parameters
    # Hyper mean for intercepts (mu_beta0)
    beta0_values = np.array([beta0[stock] for stock in stocks])
    post_var_mu0 = 1 / (1/var_0 + n_stocks/sigma2_beta0)
    post_mean_mu0 = post_var_mu0 * (mu_0/var_0 + np.sum(beta0_values)/sigma2_beta0)
    mu_beta0 = np.random.normal(post_mean_mu0, np.sqrt(post_var_mu0))

    # Hyper mean for slopes (mu_beta1)
    beta1_values = np.array([beta1[stock] for stock in stocks])
    post_var_mu1 = 1 / (1/var_0 + n_stocks/sigma2_beta1)
    post_mean_mu1 = post_var_mu1 * (mu_0/var_0 + np.sum(beta1_values)/sigma2_beta1)
    mu_beta1 = np.random.normal(post_mean_mu1, np.sqrt(post_var_mu1))

    # Hyper variance for intercepts (sigma2_beta0)
    a_post_hyper = a_hyper + n_stocks/2
    b_post_hyper = b_hyper + np.sum((beta0_values - mu_beta0)**2)/2
    sigma2_beta0 = 1 / np.random.gamma(a_post_hyper, 1/b_post_hyper)

    # Hyper variance for slopes (sigma2_beta1)
    b_post_hyper = b_hyper + np.sum((beta1_values - mu_beta1)**2)/2
    sigma2_beta1 = 1 / np.random.gamma(a_post_hyper, 1/b_post_hyper)

    # Store samples after burn-in
    if iteration >= burn_in:
        samples_mu_beta0.append(mu_beta0)
        samples_mu_beta1.append(mu_beta1)
        samples_sigma2_beta0.append(sigma2_beta0)
        samples_sigma2_beta1.append(sigma2_beta1)
        for stock in stocks:
            samples_beta0[stock].append(beta0[stock])
            samples_beta1[stock].append(beta1[stock])
            samples_sigma2[stock].append(sigma2[stock])

# Posterior predictive mean for NESTLEIND at final date
final_date_index = n  # Last position
beta0_nestleind_mean = np.mean(samples_beta0['NESTLEIND'])
beta1_nestleind_mean = np.mean(samples_beta1['NESTLEIND'])

posterior_pred_mean_nestleind = beta0_nestleind_mean + beta1_nestleind_mean * final_date_index

print(f"\n   REPORT: Posterior predictive mean of Close_NESTLEIND at final date: {posterior_pred_mean_nestleind:.4f}")

# =============================================================================
# 5. Two-Regime Markov Switching Model for BRITANNIA Returns
# =============================================================================
print("\n5. Estimating 2-regime Markov switching model for BRITANNIA returns...")

# Calculate percentage returns for BRITANNIA
returns_britannia = ((unified['Close_BRITANNIA'] - unified['Close_BRITANNIA'].shift(1)) /
                      unified['Close_BRITANNIA'].shift(1)) * 100
returns_britannia = returns_britannia.dropna()

# Use statsmodels Markov switching model
try:
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    # Fit Markov switching model with switching mean and variance
    model = MarkovRegression(
        returns_britannia,
        k_regimes=2,
        trend='c',
        switching_variance=True
    )

    results = model.fit(search_reps=50)

    # Get smoothed probabilities for regime 2 (index 1)
    smoothed_probs = results.smoothed_marginal_probabilities

    # Probability of regime 2 at final date
    # smoothed_probs is a DataFrame with columns 0 and 1 for each regime
    prob_regime2_final = smoothed_probs[1].iloc[-1]

    print(f"\n   REPORT: Smoothed probability of regime 2 at final date: {prob_regime2_final:.4f}")

except Exception as e:
    print(f"   Error with statsmodels: {e}")
    print("   Attempting alternative implementation...")

    # Alternative: Simple EM-based Markov Switching
    from scipy.stats import norm
    from scipy.optimize import minimize

    y = returns_britannia.values
    T = len(y)

    # Initialize parameters
    mu1, mu2 = np.percentile(y, 25), np.percentile(y, 75)
    sigma1, sigma2 = np.std(y) * 0.5, np.std(y) * 1.5
    p11, p22 = 0.9, 0.9  # Transition probabilities

    # EM Algorithm for Markov Switching
    for em_iter in range(100):
        # E-step: Hamilton filter
        xi_pred = np.zeros((T, 2))
        xi_filt = np.zeros((T, 2))
        likelihood = np.zeros((T, 2))

        # Transition matrix
        P = np.array([[p11, 1-p11], [1-p22, p22]])

        # Initial probabilities (stationary distribution)
        A = np.vstack([P.T - np.eye(2), np.ones(2)])
        b = np.array([0, 0, 1])
        pi_stat = np.linalg.lstsq(A, b, rcond=None)[0]

        for t in range(T):
            # Likelihoods
            likelihood[t, 0] = norm.pdf(y[t], mu1, sigma1)
            likelihood[t, 1] = norm.pdf(y[t], mu2, sigma2)

            if t == 0:
                xi_pred[t] = pi_stat
            else:
                xi_pred[t] = P.T @ xi_filt[t-1]

            # Filtered probabilities
            xi_filt[t] = xi_pred[t] * likelihood[t]
            xi_filt[t] = xi_filt[t] / (np.sum(xi_filt[t]) + 1e-10)

        # Backward smoothing (Kim smoother)
        xi_smooth = np.zeros((T, 2))
        xi_smooth[-1] = xi_filt[-1]

        for t in range(T-2, -1, -1):
            xi_smooth[t] = xi_filt[t] * (P @ (xi_smooth[t+1] / (xi_pred[t+1] + 1e-10)))

        # M-step: Update parameters
        gamma = xi_smooth

        # Update means
        mu1 = np.sum(gamma[:, 0] * y) / (np.sum(gamma[:, 0]) + 1e-10)
        mu2 = np.sum(gamma[:, 1] * y) / (np.sum(gamma[:, 1]) + 1e-10)

        # Update variances
        sigma1 = np.sqrt(np.sum(gamma[:, 0] * (y - mu1)**2) / (np.sum(gamma[:, 0]) + 1e-10))
        sigma2 = np.sqrt(np.sum(gamma[:, 1] * (y - mu2)**2) / (np.sum(gamma[:, 1]) + 1e-10))

        # Update transition probabilities
        xi_joint = np.zeros((T-1, 2, 2))
        for t in range(T-1):
            for i in range(2):
                for j in range(2):
                    xi_joint[t, i, j] = (xi_filt[t, i] * P[i, j] *
                                         likelihood[t+1, j] *
                                         xi_smooth[t+1, j] /
                                         (xi_pred[t+1, j] + 1e-10))

        xi_joint_sum = np.sum(xi_joint, axis=0)
        p11 = xi_joint_sum[0, 0] / (np.sum(xi_joint_sum[0, :]) + 1e-10)
        p22 = xi_joint_sum[1, 1] / (np.sum(xi_joint_sum[1, :]) + 1e-10)

    # Final smoothed probability of regime 2 at last observation
    prob_regime2_final = xi_smooth[-1, 1]

    print(f"\n   REPORT: Smoothed probability of regime 2 at final date: {prob_regime2_final:.4f}")

# =============================================================================
# 6. Line Chart - Closing Price Comparison
# =============================================================================
print("\n6. Creating line chart for closing price comparison...")

plt.figure(figsize=(12, 6))
plt.plot(unified.index, unified['Close_HINDUNILVR'], label='HINDUNILVR')
plt.plot(unified.index, unified['Close_BRITANNIA'], label='BRITANNIA')
plt.plot(unified.index, unified['Close_NESTLEIND'], label='NESTLEIND')

plt.title('Closing Price Comparison')
plt.xlabel('Date')
plt.ylabel('Closing Price')
plt.legend()
plt.tight_layout()
plt.savefig('closing_price_comparison.png', dpi=150)
plt.close()

print("   Chart saved as 'closing_price_comparison.png'")

# =============================================================================
# 7. Population Standard Deviations Comparison
# =============================================================================
print("\n7. Evaluating population standard deviations...")

# Calculate percentage returns for all three assets
returns_hindunilvr = ((unified['Close_HINDUNILVR'] - unified['Close_HINDUNILVR'].shift(1)) /
                       unified['Close_HINDUNILVR'].shift(1)) * 100
returns_britannia = ((unified['Close_BRITANNIA'] - unified['Close_BRITANNIA'].shift(1)) /
                      unified['Close_BRITANNIA'].shift(1)) * 100
returns_nestleind = ((unified['Close_NESTLEIND'] - unified['Close_NESTLEIND'].shift(1)) /
                      unified['Close_NESTLEIND'].shift(1)) * 100

# Drop NaN values (first observation)
returns_hindunilvr = returns_hindunilvr.dropna()
returns_britannia = returns_britannia.dropna()
returns_nestleind = returns_nestleind.dropna()

# Calculate population standard deviations (ddof=0)
std_hindunilvr = np.std(returns_hindunilvr.values, ddof=0)
std_britannia = np.std(returns_britannia.values, ddof=0)
std_nestleind = np.std(returns_nestleind.values, ddof=0)

print(f"\n   Population Std Dev HINDUNILVR: {std_hindunilvr:.6f}")
print(f"   Population Std Dev BRITANNIA: {std_britannia:.6f}")
print(f"   Population Std Dev NESTLEIND: {std_nestleind:.6f}")

# Check if HINDUNILVR has lowest std dev
if std_hindunilvr < std_britannia and std_hindunilvr < std_nestleind:
    result = 1
else:
    result = 0

print(f"\n   REPORT: HINDUNILVR has lowest population std dev: {result}")

# =============================================================================
# Summary of Results
# =============================================================================
print("\n" + "=" * 60)
print("SUMMARY OF REPORTED VALUES")
print("=" * 60)
print(f"\n1. Greatest positive daily return (HINDUNILVR): {max_positive_return:.4f}")
print(f"2. Mean of 7-day rolling average (BRITANNIA): {mean_rolling_avg:.4f}")
print(f"3. Posterior predictive mean (NESTLEIND, final date): {posterior_pred_mean_nestleind:.4f}")
print(f"4. Smoothed prob. regime 2 (BRITANNIA, final date): {prob_regime2_final:.4f}")
print(f"5. HINDUNILVR lowest population std dev (1=Yes, 0=No): {result}")
print("\n" + "=" * 60)
