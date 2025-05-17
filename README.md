# Stochastic Models for Asset Price Prediction and Risk Management

A comprehensive quantitative finance toolkit implementing stochastic models for price prediction, option pricing, volatility forecasting, and risk analytics.

## Overview

This project demonstrates advanced quantitative techniques used in financial engineering and algorithmic trading:

- **Geometric Brownian Motion (GBM)**: Stochastic differential equation modeling for asset price simulation
- **Monte Carlo Methods**: Option pricing and risk simulation with variance reduction
- **GARCH Models**: Time-varying volatility forecasting with volatility clustering
- **Risk Metrics**: Comprehensive performance analytics (Sharpe, VaR, CVaR, Greeks)

## Mathematical Background

### 1. Geometric Brownian Motion

The continuous-time stochastic process:

```
dS_t = μ S_t dt + σ S_t dW_t
```

Where:
- `S_t`: asset price at time t
- `μ`: drift coefficient (expected return)
- `σ`: volatility (standard deviation)
- `W_t`: Wiener process (Brownian motion)

**Discrete Solution**:
```
S_{t+1} = S_t × exp((μ - σ²/2)Δt + σ√Δt × Z)
```
where `Z ~ N(0,1)`

### 2. Monte Carlo Option Pricing

Under risk-neutral measure:

```
V = e^(-rT) × E[payoff(S_T)]
```

**European Call**: `max(S_T - K, 0)`  
**European Put**: `max(K - S_T, 0)`  
**Asian Call**: `max(Average(S_t) - K, 0)`

### 3. GARCH(1,1) Volatility Model

```
σ²_t = ω + α × ε²_{t-1} + β × σ²_{t-1}
```

Where:
- `ω`: long-run variance constant
- `α`: ARCH term (shock impact)
- `β`: GARCH term (persistence)
- Constraint: `α + β < 1` (stationarity)

## Installation

```bash
# Clone repository
git clone <your-repo-url>
cd quant-price-prediction

# Install dependencies
uv pip install -r requirements.txt

# Run demo
uv python demo.py
```

This generates:
1. **GBM Simulation**: 1000 simulated price paths with confidence intervals
2. **Monte Carlo Analysis**: Option prices, Greeks, convergence plots
3. **GARCH Volatility**: Conditional volatility forecasts and clustering
4. **Performance Metrics**: Sharpe ratio, VaR, drawdown analysis

## Key Features

### 1. GBM Implementation
- Analytical parameter estimation (MLE)
- Vectorized path generation
- Confidence interval calculation
- Validation against analytical solutions

### 2. Monte Carlo Options
- European/Asian option pricing
- Greek calculation (Delta, Gamma, Vega, Theta, Rho)
- Convergence analysis
- Black-Scholes validation

### 3. GARCH Volatility
- Maximum likelihood estimation
- Multi-step ahead forecasting
- Value at Risk (VaR) calculation
- Expected Shortfall (CVaR)
- Model diagnostics (AIC, BIC)

### 4. Risk Metrics
- **Return Metrics**: Total/annual returns, volatility
- **Risk-Adjusted**: Sharpe, Sortino, Calmar, Omega ratios
- **Risk Measures**: VaR, CVaR, maximum drawdown
- **Relative Performance**: Alpha, Beta, Information ratio

## Technical Implementation

### Performance Optimizations
- Vectorized NumPy operations
- Efficient memory management
- Batch processing for simulations
- Analytical solutions where available

### Statistical Validation
- Parameter estimation via MLE
- Model diagnostics (AIC/BIC)
- Convergence testing
- Out-of-sample validation

### Code Quality
- Type hints throughout
- Comprehensive docstrings
- Modular architecture
- Unit test ready

## Results

Results are visualized and saved in the `images/` directory and logs are save in [run.log](run.log).

## Theoretical Foundation

This implementation is based on:

- **Stochastic Calculus**: Itô's lemma, martingale theory
- **Financial Mathematics**: Risk-neutral valuation, no-arbitrage pricing
- **Econometrics**: Time series analysis, volatility modeling
- **Numerical Methods**: Monte Carlo simulation, finite differences

## Limitations & Assumptions

- GBM assumes log-normal prices (constant drift/volatility)
- GARCH assumes stationarity (α + β < 1)
- Monte Carlo subject to sampling error
- No transaction costs or market impact
- Continuous trading assumption

## References

1. Hull, J. C. (2018). *Options, Futures, and Other Derivatives*
2. Shreve, S. E. (2004). *Stochastic Calculus for Finance*
3. Tsay, R. S. (2010). *Analysis of Financial Time Series*
4. Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*

## License

MIT License - [LICENSE](LICENSE)
