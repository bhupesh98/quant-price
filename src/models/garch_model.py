"""
GARCH (Generalized Autoregressive Conditional Heteroskedasticity) Model
Models time-varying volatility with volatility clustering
"""

import numpy as np
import pandas as pd
from typing import Literal, Tuple
from arch import arch_model


class GARCHVolatilityModel:
    """
    GARCH(1,1) model for volatility forecasting
    
    Model: σ²_t = ω + α * ε²_{t-1} + β * σ²_{t-1}
    
    Where:
    - σ²_t: conditional variance at time t
    - ω: constant term (long-run variance)
    - α: ARCH term (impact of past shocks)
    - β: GARCH term (persistence of volatility)
    - ε_t: residual (innovation) at time t
    
    Constraint: α + β < 1 for stationarity
    """
    
    def __init__(self, returns: np.ndarray, p: int = 1, q: int = 1):
        """
        Args:
            returns: Array of log returns
            p: ARCH order (default: 1)
            q: GARCH order (default: 1)
        """
        self.returns = returns * 100  # Scale for numerical stability
        self.p = p
        self.q = q
        self.model = None
        self.result = None
        
    def fit(self, dist: Literal[
        "normal",
        "gaussian",
        "t",
        "studentst",
        "skewstudent",
        "skewt",
        "ged",
        "generalized error",
    ] = "normal") -> None:
        """
        Fit GARCH model to returns data
        
        Args:
            dist: Error distribution ('normal', 't', 'skewt')
        """
        # Create GARCH model
        self.model = arch_model(
            self.returns,
            vol='GARCH',
            p=self.p,
            q=self.q,
            dist=dist
        )
        
        # Fit model
        self.result = self.model.fit(disp='off')
        
    def forecast(self, horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forecast conditional variance
        
        Args:
            horizon: Forecast horizon (number of periods)
            
        Returns:
            Tuple of (variance_forecast, std_forecast)
        """
        if self.result is None:
            raise ValueError("Model must be fitted before forecasting")
            
        forecast = self.result.forecast(horizon=horizon)
        variance_forecast = forecast.variance.values[-1, :]
        
        # Convert back from scaled returns
        variance_forecast = variance_forecast / (100**2)
        std_forecast = np.sqrt(variance_forecast)
        
        return variance_forecast, std_forecast
    
    def get_conditional_volatility(self) -> np.ndarray:
        """
        Get fitted conditional volatility (standard deviation)
        """
        if self.result is None:
            raise ValueError("Model must be fitted first")
            
        # Get conditional variance and convert to std dev
        cond_vol = self.result.conditional_volatility / 100
        
        return np.asarray(cond_vol)
    
    def get_parameters(self) -> dict:
        """
        Get estimated model parameters
        
        Returns:
            Dictionary with omega, alpha, beta
        """
        if self.result is None:
            raise ValueError("Model must be fitted first")
            
        params = self.result.params
        
        return {
            'omega': params['omega'],
            'alpha': params['alpha[1]'],
            'beta': params['beta[1]'],
            'persistence': params['alpha[1]'] + params['beta[1]']
        }
    
    def calculate_var(self, confidence: float = 0.95, horizon: int = 1) -> float:
        """
        Calculate Value at Risk (VaR)
        
        VaR_α = μ + σ * Φ^(-1)(1-α)
        
        Args:
            confidence: Confidence level (e.g., 0.95 for 95%)
            horizon: Time horizon in periods
            
        Returns:
            VaR as percentage
        """
        from scipy.stats import norm
        
        variance_forecast, _ = self.forecast(horizon)
        sigma = np.sqrt(variance_forecast.sum())  # Aggregate over horizon
        
        # Assuming zero mean for returns (conservative)
        var = sigma * norm.ppf(1 - confidence)
        
        return var
    
    def calculate_es(self, confidence: float = 0.95, horizon: int = 1) -> float:
        """
        Calculate Expected Shortfall (Conditional VaR)
        
        ES_α = E[X | X ≤ VaR_α]
        
        Args:
            confidence: Confidence level
            horizon: Time horizon
            
        Returns:
            Expected Shortfall as percentage
        """
        from scipy.stats import norm
        
        variance_forecast, _ = self.forecast(horizon)
        sigma = np.sqrt(variance_forecast.sum())
        
        # Expected shortfall for normal distribution
        alpha = 1 - confidence
        es = sigma * norm.pdf(norm.ppf(alpha)) / alpha
        
        return es
    
    def model_diagnostics(self) -> dict:
        """
        Get model diagnostic statistics
        
        Returns:
            Dictionary with AIC, BIC, log-likelihood
        """
        if self.result is None:
            raise ValueError("Model must be fitted first")
            
        return {
            'AIC': self.result.aic,
            'BIC': self.result.bic,
            'log_likelihood': self.result.loglikelihood,
            'parameters': self.get_parameters()
        }


def realized_volatility(returns: np.ndarray, window: int = 20) -> np.ndarray:
    """
    Calculate rolling realized volatility (historical volatility)
    
    Args:
        returns: Log returns
        window: Rolling window size
        
    Returns:
        Array of realized volatilities
    """
    return pd.Series(returns).rolling(window).std().values * np.sqrt(252)


def ewma_volatility(returns: np.ndarray, lambda_param: float = 0.94) -> np.ndarray:
    """
    Exponentially Weighted Moving Average (EWMA) volatility
    Used by RiskMetrics
    
    σ²_t = λ * σ²_{t-1} + (1-λ) * r²_{t-1}
    
    Args:
        returns: Log returns
        lambda_param: Decay parameter (typical: 0.94 for daily data)
        
    Returns:
        Array of EWMA volatilities
    """
    n = len(returns)
    var = np.zeros(n)
    var[0] = returns[0]**2
    
    for t in range(1, n):
        var[t] = lambda_param * var[t-1] + (1 - lambda_param) * returns[t-1]**2
        
    return np.sqrt(var * 252)  # Annualize