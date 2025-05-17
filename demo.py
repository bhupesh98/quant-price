"""
Main Demo: Stochastic Price Prediction and Risk Analysis
Demonstrates GBM, Monte Carlo, GARCH, and risk metrics
"""

import sys
sys.path.append('src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from models.gbm import GeometricBrownianMotion
from models.monte_carlo import MonteCarloOptionPricer, black_scholes_call
from models.garch_model import GARCHVolatilityModel
from utils.data_loader import (
    load_stock_data, 
    calculate_returns, 
    estimate_parameters_from_data,
)
from utils.metrics import calculate_all_metrics, print_performance_summary

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (14, 10)


def demo_gbm_simulation(ticker: str = 'AAPL'):
    """
    Demonstrate Geometric Brownian Motion price simulation
    """
    print("\n" + "="*80)
    print("PART 1: GEOMETRIC BROWNIAN MOTION SIMULATION")
    print("="*80)
    
    # Load historical data
    print(f"\nLoading {ticker} data...")
    data = load_stock_data(ticker, period='2y')
    
    # Handle both single ticker and multi-ticker data
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close'][ticker].values
    else:
        prices = data['Close'].values if 'Close' in data.columns else data['Adj Close'].values
    
    # Remove NaN values
    prices = prices[~np.isnan(prices)]
    
    # Estimate parameters from historical data
    mu, sigma = estimate_parameters_from_data(prices)
    print(f"\nEstimated Parameters from Historical Data:")
    print(f"  Drift (μ):       {mu:.4f} ({mu*100:.2f}% annual)")
    print(f"  Volatility (σ):  {sigma:.4f} ({sigma*100:.2f}% annual)")
    
    # Initialize GBM model
    S0 = prices[-1]
    T = 1.0  # 1 year forecast
    dt = 1/252  # Daily steps
    
    gbm = GeometricBrownianMotion(S0, mu, sigma, T, dt)
    
    # Simulate multiple paths
    print(f"\nSimulating 1000 price paths for 1 year...")
    n_paths = 1000
    paths = gbm.simulate_paths(n_paths, seed=42)
    
    # Get confidence intervals
    mean_path, lower_bound, upper_bound = gbm.get_confidence_intervals(n_paths=10000)
    
    # Plotting
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot sample paths
    time_steps = np.linspace(0, T, gbm.n_steps + 1)
    for i in range(min(50, n_paths)):
        ax1.plot(time_steps, paths[i], alpha=0.3, linewidth=0.5)
    
    ax1.plot(time_steps, mean_path, 'r-', linewidth=2, label='Expected Path')
    ax1.fill_between(time_steps, lower_bound, upper_bound, alpha=0.2, 
                     color='red', label='95% Confidence Interval')
    ax1.axhline(y=S0, color='black', linestyle='--', label=f'Initial Price: ${S0:.2f}')
    ax1.set_xlabel('Time (years)')
    ax1.set_ylabel('Stock Price ($)')
    ax1.set_title(f'{ticker} - GBM Simulated Price Paths')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Distribution of final prices
    final_prices = paths[:, -1]
    ax2.hist(final_prices, bins=50, density=True, alpha=0.7, edgecolor='black')
    ax2.axvline(x=np.mean(final_prices), color='r', linestyle='--', 
                linewidth=2, label=f'Mean: ${np.mean(final_prices):.2f}')
    ax2.axvline(x=np.median(final_prices), color='g', linestyle='--', 
                linewidth=2, label=f'Median: ${np.median(final_prices):.2f}')
    ax2.set_xlabel('Final Price ($)')
    ax2.set_ylabel('Probability Density')
    ax2.set_title('Distribution of Final Prices (1 Year)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/gbm_simulation.png', dpi=300, bbox_inches='tight')
    print("\n✓ Plot saved as 'images/gbm_simulation.png'")
    
    # Statistics
    print(f"\nFinal Price Statistics (1 Year Forecast):")
    print(f"  Mean:              ${np.mean(final_prices):.2f}")
    print(f"  Median:            ${np.median(final_prices):.2f}")
    print(f"  Std Dev:           ${np.std(final_prices):.2f}")
    print(f"  95% CI:            ${lower_bound[-1]:.2f} - ${upper_bound[-1]:.2f}")


def demo_monte_carlo_options():
    """
    Demonstrate Monte Carlo option pricing
    """
    print("\n" + "="*80)
    print("PART 2: MONTE CARLO OPTION PRICING")
    print("="*80)
    
    # Option parameters
    S0 = 100.0      # Current stock price
    K = 105.0       # Strike price
    T = 0.5         # 6 months to expiry
    r = 0.05        # 5% risk-free rate
    sigma = 0.25    # 25% volatility
    
    print(f"\nOption Parameters:")
    print(f"  Spot Price (S₀):        ${S0:.2f}")
    print(f"  Strike Price (K):       ${K:.2f}")
    print(f"  Time to Maturity (T):   {T:.2f} years")
    print(f"  Risk-free Rate (r):     {r*100:.1f}%")
    print(f"  Volatility (σ):         {sigma*100:.1f}%")
    
    # Initialize pricer
    pricer = MonteCarloOptionPricer(S0, K, T, r, sigma)
    
    # Price European call
    print(f"\nPricing European Call Option...")
    n_sims = 100000
    mc_call, mc_se = pricer.price_european_call(n_sims)
    bs_call = black_scholes_call(S0, K, T, r, sigma)
    
    print(f"  Monte Carlo Price:      ${mc_call:.4f} ± ${mc_se:.4f}")
    print(f"  Black-Scholes Price:    ${bs_call:.4f}")
    print(f"  Difference:             ${abs(mc_call - bs_call):.4f}")
    print(f"  Relative Error:         {abs(mc_call - bs_call)/bs_call*100:.2f}%")
    
    # Price European put
    mc_put, _ = pricer.price_european_put(n_sims)
    print(f"\n  European Put Price:     ${mc_put:.4f}")
    
    # Price Asian call
    mc_asian, _ = pricer.price_asian_call(n_sims)
    print(f"  Asian Call Price:       ${mc_asian:.4f}")
    
    # Calculate Greeks
    print(f"\nCalculating Option Greeks...")
    greeks = pricer.calculate_greeks(n_sims)
    print(f"  Delta (∂V/∂S):          {greeks['delta']:.4f}")
    print(f"  Gamma (∂²V/∂S²):        {greeks['gamma']:.6f}")
    print(f"  Vega (∂V/∂σ):           {greeks['vega']:.4f}")
    print(f"  Theta (∂V/∂t):          {greeks['theta']:.4f}")
    print(f"  Rho (∂V/∂r):            {greeks['rho']:.4f}")
    
    # Visualize convergence
    print(f"\nAnalyzing Monte Carlo Convergence...")
    sim_sizes = [1000, 5000, 10000, 50000, 100000]
    mc_prices = []
    mc_errors = []
    
    for n in sim_sizes:
        price, se = pricer.price_european_call(n)
        mc_prices.append(price)
        mc_errors.append(se)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(sim_sizes, mc_prices, yerr=mc_errors, fmt='o-', 
                capsize=5, label='Monte Carlo')
    ax.axhline(y=bs_call, color='r', linestyle='--', 
               linewidth=2, label='Black-Scholes')
    ax.set_xscale('log')
    ax.set_xlabel('Number of Simulations')
    ax.set_ylabel('Option Price ($)')
    ax.set_title('Monte Carlo Convergence Analysis')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/monte_carlo_convergence.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved as 'images/monte_carlo_convergence.png'")


def demo_garch_volatility(ticker: str = 'SPY'):
    """
    Demonstrate GARCH volatility modeling
    """
    print("\n" + "="*80)
    print("PART 3: GARCH VOLATILITY MODELING")
    print("="*80)
    
    # Load data
    print(f"\nLoading {ticker} data...")
    data = load_stock_data(ticker, period='2y')
    
    # Handle both single ticker and multi-ticker data
    if isinstance(data.columns, pd.MultiIndex):
        prices_series = data['Close'][ticker]
    else:
        prices_series = data['Close'] if 'Close' in data.columns else data['Adj Close']
    
    # Remove NaN values
    prices_series = prices_series.dropna()
    returns = calculate_returns(prices_series, method='log')
    
    # Fit GARCH model
    print(f"\nFitting GARCH(1,1) model...")
    garch = GARCHVolatilityModel(returns)
    garch.fit()
    
    # Get parameters
    params = garch.get_parameters()
    print(f"\nEstimated GARCH Parameters:")
    print(f"  ω (omega):           {params['omega']:.6f}")
    print(f"  α (alpha):           {params['alpha']:.6f}")
    print(f"  β (beta):            {params['beta']:.6f}")
    print(f"  Persistence (α+β):   {params['persistence']:.6f}")
    
    if params['persistence'] >= 1:
        print(f"  ⚠ Warning: Non-stationary (α+β ≥ 1)")
    
    # Forecast volatility
    horizon = 10
    var_forecast, std_forecast = garch.forecast(horizon)
    
    print(f"\nVolatility Forecast (next {horizon} days):")
    for i, vol in enumerate(std_forecast, 1):
        print(f"  Day {i}: {vol*100:.2f}%")
    
    # Risk metrics
    var_95 = garch.calculate_var(confidence=0.95, horizon=1)
    es_95 = garch.calculate_es(confidence=0.95, horizon=1)
    
    print(f"\nRisk Metrics (1-day horizon):")
    print(f"  Value at Risk (95%):     {var_95*100:.2f}%")
    print(f"  Expected Shortfall (95%): {es_95*100:.2f}%")
    
    # Model diagnostics
    diagnostics = garch.model_diagnostics()
    print(f"\nModel Diagnostics:")
    print(f"  AIC:                     {diagnostics['AIC']:.2f}")
    print(f"  BIC:                     {diagnostics['BIC']:.2f}")
    print(f"  Log-Likelihood:          {diagnostics['log_likelihood']:.2f}")
    
    # Visualization
    cond_vol = garch.get_conditional_volatility()
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Returns and conditional volatility
    dates = data.index[1:]
    ax1.plot(dates, returns*100, alpha=0.5, label='Returns')
    ax1.set_ylabel('Returns (%)')
    ax1.set_title(f'{ticker} - Returns and GARCH Conditional Volatility')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(dates, cond_vol*100, color='red', linewidth=2, 
                  label='Conditional Volatility')
    ax1_twin.set_ylabel('Volatility (%)', color='red')
    ax1_twin.tick_params(axis='y', labelcolor='red')
    ax1_twin.legend(loc='upper right')
    
    # Volatility clustering visualization
    ax2.scatter(returns[:-1]*100, returns[1:]*100, alpha=0.3, s=10)
    ax2.set_xlabel('Return at t (%)')
    ax2.set_ylabel('Return at t+1 (%)')
    ax2.set_title('Volatility Clustering (Serial Correlation)')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('images/garch_volatility.png', dpi=300, bbox_inches='tight')
    print("\n✓ Plot saved as 'images/garch_volatility.png'")


def demo_performance_metrics(ticker: str = 'AAPL'):
    """
    Demonstrate comprehensive performance metrics
    """
    print("\n" + "="*80)
    print("PART 4: PERFORMANCE METRICS & RISK ANALYSIS")
    print("="*80)
    
    # Load data
    print(f"\nLoading {ticker} and SPY (benchmark) data...")
    stock_data = load_stock_data(ticker, period='2y')
    spy_data = load_stock_data('SPY', period='2y')
    
    # Handle both single ticker and multi-ticker data
    if isinstance(stock_data.columns, pd.MultiIndex):
        stock_prices = stock_data['Close'][ticker]
    else:
        stock_prices = stock_data['Close'] if 'Close' in stock_data.columns else stock_data['Adj Close']
    
    if isinstance(spy_data.columns, pd.MultiIndex):
        spy_prices = spy_data['Close']['SPY']
    else:
        spy_prices = spy_data['Close'] if 'Close' in spy_data.columns else spy_data['Adj Close']
    
    # Remove NaN and calculate returns
    stock_prices = stock_prices.dropna()
    spy_prices = spy_prices.dropna()
    
    stock_returns = calculate_returns(stock_prices)
    spy_returns = calculate_returns(spy_prices)
    
    # Align dates
    min_len = min(len(stock_returns), len(spy_returns))
    stock_returns = stock_returns[-min_len:]
    spy_returns = spy_returns[-min_len:]
    
    # Calculate metrics
    print(f"\nCalculating performance metrics...")
    metrics = calculate_all_metrics(stock_returns, spy_returns)
    
    # Print summary
    print_performance_summary(metrics)
    
    # Visualize returns distribution
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    # Returns histogram
    ax1.hist(stock_returns*100, bins=50, density=True, alpha=0.7, 
             edgecolor='black', label=ticker)
    ax1.hist(spy_returns*100, bins=50, density=True, alpha=0.5, 
             edgecolor='black', label='SPY')
    ax1.set_xlabel('Daily Returns (%)')
    ax1.set_ylabel('Probability Density')
    ax1.set_title('Returns Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Cumulative returns
    cum_stock = (1 + stock_returns).cumprod()
    cum_spy = (1 + spy_returns).cumprod()
    
    ax2.plot(cum_stock, label=ticker, linewidth=2)
    ax2.plot(cum_spy, label='SPY', linewidth=2)
    ax2.set_xlabel('Trading Days')
    ax2.set_ylabel('Cumulative Return')
    ax2.set_title('Cumulative Returns')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Rolling Sharpe ratio
    window = 60
    rolling_sharpe = []
    for i in range(window, len(stock_returns)):
        window_returns = stock_returns[i-window:i]
        sharpe = np.sqrt(252) * window_returns.mean() / window_returns.std()
        rolling_sharpe.append(sharpe)
    
    ax3.plot(rolling_sharpe, linewidth=2)
    ax3.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax3.set_xlabel('Trading Days')
    ax3.set_ylabel('Sharpe Ratio')
    ax3.set_title(f'Rolling {window}-Day Sharpe Ratio')
    ax3.grid(True, alpha=0.3)
    
    # Drawdown chart
    cumulative = (1 + stock_returns).cumprod()
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max * 100
    
    ax4.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.7, 
                     color='red', label='Drawdown')
    ax4.set_xlabel('Trading Days')
    ax4.set_ylabel('Drawdown (%)')
    ax4.set_title('Drawdown Analysis')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/performance_metrics.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved as 'images/performance_metrics.png'")


def main():
    """
    Run complete demonstration
    """
    print("\n" + "="*80)
    print("STOCHASTIC PRICE PREDICTION & RISK ANALYSIS")
    print("Comprehensive Quantitative Finance Demonstration")
    print("="*80)
    
    # Run all demos
    demo_gbm_simulation('AAPL')
    demo_monte_carlo_options()
    demo_garch_volatility('SPY')
    demo_performance_metrics('AAPL')
    
    print("\n" + "="*80)
    print("DEMONSTRATION COMPLETE")
    print("="*80)
    print("\nGenerated Files:")
    print("  • images/gbm_simulation.png")
    print("  • images/monte_carlo_convergence.png")
    print("  • images/garch_volatility.png")
    print("  • images/performance_metrics.png")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()