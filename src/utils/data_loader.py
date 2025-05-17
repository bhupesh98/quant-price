"""
Data loading and preprocessing utilities
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Tuple, Optional


def load_stock_data(ticker: str, 
                   start_date: Optional[str] = None,
                   end_date: Optional[str] = None,
                   period: str = '2y') -> pd.DataFrame | None:
    """
    Load stock data from Yahoo Finance
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        period: Period if dates not specified ('1y', '2y', '5y', etc.)
        
    Returns:
        DataFrame with OHLCV data or None if download fails
    """
    if start_date and end_date:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    else:
        data = yf.download(ticker, period=period, progress=False)
    return data


def calculate_returns(prices: pd.Series, method: str = 'log') -> np.ndarray:
    """
    Calculate returns from price series
    
    Args:
        prices: Price series
        method: 'log' for log returns or 'simple' for arithmetic returns
        
    Returns:
        Array of returns
    """
    if method == 'log':
        returns = np.log(prices / prices.shift(1))
    elif method == 'simple':
        returns = prices.pct_change()
    else:
        raise ValueError("method must be 'log' or 'simple'")
        
    return returns.dropna().values # type: ignore


def estimate_parameters_from_data(prices: np.ndarray, 
                                  dt: float = 1/252) -> Tuple[float, float]:
    """
    Estimate drift (μ) and volatility (σ) from historical prices
    
    Uses Maximum Likelihood Estimation (MLE)
    
    Args:
        prices: Historical price array
        dt: Time increment (default: 1 trading day = 1/252 years)
        
    Returns:
        Tuple of (mu, sigma) - annualized parameters
    """
    # Calculate log returns
    log_returns = np.diff(np.log(prices))
    
    # Sample estimates
    mean_return = np.mean(log_returns)
    std_return = np.std(log_returns, ddof=1)
    
    # Annualize
    mu = mean_return / dt + 0.5 * (std_return / np.sqrt(dt))**2
    sigma = std_return / np.sqrt(dt)
    
    return mu, sigma


def train_test_split_timeseries(data: pd.DataFrame, 
                                test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split time series data maintaining temporal order
    
    Args:
        data: Time series DataFrame
        test_size: Proportion for test set (default: 20%)
        
    Returns:
        Tuple of (train_data, test_data)
    """
    split_idx = int(len(data) * (1 - test_size))
    train = data.iloc[:split_idx]
    test = data.iloc[split_idx:]
    
    return train, test


def calculate_rolling_statistics(returns: np.ndarray, 
                                 window: int = 20) -> pd.DataFrame:
    """
    Calculate rolling statistics for returns
    
    Args:
        returns: Return series
        window: Rolling window size
        
    Returns:
        DataFrame with rolling mean, std, skewness, kurtosis
    """
    returns_series = pd.Series(returns)
    
    stats = pd.DataFrame({
        'mean': returns_series.rolling(window).mean(),
        'std': returns_series.rolling(window).std(),
        'skew': returns_series.rolling(window).skew(),
        'kurtosis': returns_series.rolling(window).kurt()
    })
    
    return stats


def get_risk_free_rate() -> float:
    """
    Get current risk-free rate (10-year Treasury yield)
    
    Returns:
        Annual risk-free rate as decimal
    """
    try:
        treasury = yf.Ticker("^TNX")
        rate = treasury.history(period="1d")['Close'].iloc[-1] / 100
        return rate
    except Exception:
        # Fallback to approximate current rate
        return 0.04  # 4% as default


def normalize_prices(prices: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    Normalize price series
    
    Args:
        prices: Price array
        method: 'minmax' or 'zscore'
        
    Returns:
        Normalized prices
    """
    if method == 'minmax':
        return (prices - prices.min()) / (prices.max() - prices.min())
    elif method == 'zscore':
        return (prices - prices.mean()) / prices.std()
    else:
        raise ValueError("method must be 'minmax' or 'zscore'")


def detect_outliers(returns: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """
    Detect outliers using z-score method
    
    Args:
        returns: Return series
        threshold: Number of standard deviations
        
    Returns:
        Boolean array indicating outliers
    """
    z_scores = np.abs((returns - returns.mean()) / returns.std())
    return z_scores > threshold


def calculate_correlation_matrix(tickers: list, period: str = '1y') -> pd.DataFrame:
    """
    Calculate correlation matrix for multiple stocks
    
    Args:
        tickers: List of stock ticker symbols
        period: Time period for data
        
    Returns:
        Correlation matrix DataFrame
    """
    prices = pd.DataFrame()
    
    for ticker in tickers:
        data = yf.download(ticker, period=period, progress=False)
        if data is not None and not data.empty:
            prices[ticker] = data['Adj Close']
        
    returns = prices.pct_change().dropna()
    correlation = returns.corr()
    
    return correlation