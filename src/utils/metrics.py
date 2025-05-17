"""
Performance metrics and risk analytics
"""

import numpy as np
from typing import Optional
from scipy import stats


def sharpe_ratio(
    returns: np.ndarray, risk_free_rate: float = 0.04, periods_per_year: int = 252
) -> float:
    """
    Calculate Sharpe ratio: (mean return - risk-free rate) / std dev

    Measures risk-adjusted return

    Args:
        returns: Return series
        risk_free_rate: Annual risk-free rate
        periods_per_year: Trading periods per year (252 for daily)

    Returns:
        Annualized Sharpe ratio
    """
    excess_returns = returns - risk_free_rate / periods_per_year
    return np.sqrt(periods_per_year) * excess_returns.mean() / returns.std()


def sortino_ratio(
    returns: np.ndarray, risk_free_rate: float = 0.04, periods_per_year: int = 252
) -> float:
    """
    Calculate Sortino ratio: only penalizes downside volatility

    Args:
        returns: Return series
        risk_free_rate: Annual risk-free rate
        periods_per_year: Trading periods per year

    Returns:
        Annualized Sortino ratio
    """
    excess_returns = returns - risk_free_rate / periods_per_year
    downside_returns = returns[returns < 0]

    if len(downside_returns) == 0:
        return np.inf

    downside_std = downside_returns.std()
    return np.sqrt(periods_per_year) * excess_returns.mean() / downside_std


def calmar_ratio(returns: np.ndarray, periods_per_year: int = 252) -> float:
    """
    Calculate Calmar ratio: annual return / max drawdown

    Args:
        returns: Return series
        periods_per_year: Trading periods per year

    Returns:
        Calmar ratio
    """
    annual_return = returns.mean() * periods_per_year
    max_dd = maximum_drawdown(returns)

    if max_dd == 0:
        return np.inf

    return annual_return / abs(max_dd)


def maximum_drawdown(returns: np.ndarray) -> float:
    """
    Calculate maximum drawdown: largest peak-to-trough decline

    Args:
        returns: Return series

    Returns:
        Maximum drawdown as negative percentage
    """
    cumulative = (1 + returns).cumprod()
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max

    return drawdown.min()


def value_at_risk(
    returns: np.ndarray, confidence: float = 0.95, method: str = "historical"
) -> float:
    """
    Calculate Value at Risk (VaR)

    VaR is the maximum loss at a given confidence level

    Args:
        returns: Return series
        confidence: Confidence level (e.g., 0.95 for 95%)
        method: 'historical' or 'parametric'

    Returns:
        VaR as negative percentage
    """
    if method == "historical":
        return float(np.percentile(returns, (1 - confidence) * 100))
    elif method == "parametric":
        # Assumes normal distribution
        mean = returns.mean()
        std = returns.std()
        return mean + std * stats.norm.ppf(1 - confidence)
    else:
        raise ValueError("method must be 'historical' or 'parametric'")


def conditional_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """
    Calculate Conditional VaR (Expected Shortfall/CVaR)

    Average loss beyond VaR threshold

    Args:
        returns: Return series
        confidence: Confidence level

    Returns:
        CVaR as negative percentage
    """
    var = value_at_risk(returns, confidence, method="historical")
    cvar = returns[returns <= var].mean()

    return cvar


def information_ratio(
    returns: np.ndarray, benchmark_returns: np.ndarray, periods_per_year: int = 252
) -> float:
    """
    Calculate Information Ratio: excess return / tracking error

    Measures performance relative to benchmark

    Args:
        returns: Strategy returns
        benchmark_returns: Benchmark returns
        periods_per_year: Trading periods per year

    Returns:
        Annualized information ratio
    """
    excess_returns = returns - benchmark_returns
    tracking_error = excess_returns.std()

    if tracking_error == 0:
        return np.inf

    return np.sqrt(periods_per_year) * excess_returns.mean() / tracking_error


def beta(returns: np.ndarray, market_returns: np.ndarray) -> float:
    """
    Calculate beta: covariance(returns, market) / variance(market)

    Measures systematic risk relative to market

    Args:
        returns: Asset returns
        market_returns: Market returns

    Returns:
        Beta coefficient
    """
    covariance = np.cov(returns, market_returns)[0, 1]
    market_variance = np.var(market_returns)

    return covariance / market_variance


def alpha(
    returns: np.ndarray,
    market_returns: np.ndarray,
    risk_free_rate: float = 0.04,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate Jensen's alpha: excess return vs CAPM prediction

    Alpha = R_p - [R_f + β(R_m - R_f)]

    Args:
        returns: Portfolio returns
        market_returns: Market returns
        risk_free_rate: Annual risk-free rate
        periods_per_year: Trading periods per year

    Returns:
        Annualized alpha
    """
    rf_period = risk_free_rate / periods_per_year

    portfolio_return = returns.mean()
    market_return = market_returns.mean()
    beta_val = beta(returns, market_returns)

    alpha_val = portfolio_return - (rf_period + beta_val * (market_return - rf_period))

    return alpha_val * periods_per_year


def omega_ratio(returns: np.ndarray, threshold: float = 0.0) -> float:
    """
    Calculate Omega ratio: probability-weighted gains / losses

    Args:
        returns: Return series
        threshold: Return threshold (default: 0)

    Returns:
        Omega ratio
    """
    gains = returns[returns > threshold] - threshold
    losses = threshold - returns[returns < threshold]

    if losses.sum() == 0:
        return np.inf

    return gains.sum() / losses.sum()


def hit_ratio(predictions: np.ndarray, actuals: np.ndarray) -> float:
    """
    Calculate directional accuracy (hit ratio)

    Percentage of correct direction predictions

    Args:
        predictions: Predicted returns/directions
        actuals: Actual returns/directions

    Returns:
        Hit ratio between 0 and 1
    """
    correct = np.sign(predictions) == np.sign(actuals)
    return correct.mean()


def calculate_all_metrics(
    returns: np.ndarray,
    benchmark_returns: Optional[np.ndarray] = None,
    risk_free_rate: float = 0.04,
) -> dict:
    """
    Calculate comprehensive performance metrics

    Args:
        returns: Strategy returns
        benchmark_returns: Optional benchmark returns
        risk_free_rate: Annual risk-free rate

    Returns:
        Dictionary of all metrics
    """
    metrics = {
        "total_return": (1 + returns).prod() - 1,
        "annual_return": returns.mean() * 252,
        "annual_volatility": returns.std() * np.sqrt(252),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate),
        "sortino_ratio": sortino_ratio(returns, risk_free_rate),
        "calmar_ratio": calmar_ratio(returns),
        "max_drawdown": maximum_drawdown(returns),
        "var_95": value_at_risk(returns, 0.95),
        "cvar_95": conditional_var(returns, 0.95),
        "omega_ratio": omega_ratio(returns),
        "skewness": stats.skew(returns),
        "kurtosis": stats.kurtosis(returns),
    }

    if benchmark_returns is not None:
        metrics.update(
            {
                "beta": beta(returns, benchmark_returns),
                "alpha": alpha(returns, benchmark_returns, risk_free_rate),
                "information_ratio": information_ratio(returns, benchmark_returns),
            }
        )

    return metrics


def print_performance_summary(metrics: dict) -> None:
    """
    Print formatted performance summary

    Args:
        metrics: Dictionary of performance metrics
    """
    print("\n" + "=" * 60)
    print("PERFORMANCE METRICS SUMMARY")
    print("=" * 60)

    print("\nReturn Metrics:")
    print(f"  Total Return:        {metrics['total_return'] * 100:>10.2f}%")
    print(f"  Annual Return:       {metrics['annual_return'] * 100:>10.2f}%")
    print(f"  Annual Volatility:   {metrics['annual_volatility'] * 100:>10.2f}%")

    print("\nRisk-Adjusted Returns:")
    print(f"  Sharpe Ratio:        {metrics['sharpe_ratio']:>10.3f}")
    print(f"  Sortino Ratio:       {metrics['sortino_ratio']:>10.3f}")
    print(f"  Calmar Ratio:        {metrics['calmar_ratio']:>10.3f}")
    print(f"  Omega Ratio:         {metrics['omega_ratio']:>10.3f}")

    print("\nRisk Metrics:")
    print(f"  Maximum Drawdown:    {metrics['max_drawdown'] * 100:>10.2f}%")
    print(f"  VaR (95%):          {metrics['var_95'] * 100:>10.2f}%")
    print(f"  CVaR (95%):         {metrics['cvar_95'] * 100:>10.2f}%")

    print("\nDistribution:")
    print(f"  Skewness:           {metrics['skewness']:>10.3f}")
    print(f"  Kurtosis:           {metrics['kurtosis']:>10.3f}")

    if "beta" in metrics:
        print("\nRelative to Benchmark:")
        print(f"  Beta:               {metrics['beta']:>10.3f}")
        print(f"  Alpha:              {metrics['alpha'] * 100:>10.2f}%")
        print(f"  Information Ratio:  {metrics['information_ratio']:>10.3f}")

    print("\n" + "=" * 60 + "\n")
