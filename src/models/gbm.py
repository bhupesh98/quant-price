"""
Geometric Brownian Motion (GBM) Implementation
Simulates stock price paths using stochastic differential equations
"""

import numpy as np
from typing import Tuple, Optional


class GeometricBrownianMotion:
    """
    Implements GBM for stock price simulation
    
    dS_t = μ * S_t * dt + σ * S_t * dW_t
    
    Discrete form:
    S_{t+1} = S_t * exp((μ - σ²/2) * dt + σ * sqrt(dt) * Z)
    where Z ~ N(0,1)
    """
    
    def __init__(self, S0: float, mu: float, sigma: float, T: float, dt: float):
        """
        Args:
            S0: Initial stock price
            mu: Drift coefficient (expected return)
            sigma: Volatility (standard deviation of returns)
            T: Time horizon in years
            dt: Time step size
        """
        self.S0 = S0
        self.mu = mu
        self.sigma = sigma
        self.T = T
        self.dt = dt
        self.n_steps = int(T / dt)
        
    def simulate_path(self, seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate a single price path
        
        Returns:
            Array of stock prices over time
        """
        if seed is not None:
            np.random.seed(seed)
            
        # Generate random shocks from standard normal distribution
        Z = np.random.standard_normal(self.n_steps)
        
        # Initialize price array
        S = np.zeros(self.n_steps + 1)
        S[0] = self.S0
        
        # Calculate drift and diffusion terms
        drift = (self.mu - 0.5 * self.sigma**2) * self.dt
        diffusion = self.sigma * np.sqrt(self.dt)
        
        # Simulate path using exact solution
        for t in range(1, self.n_steps + 1):
            S[t] = S[t-1] * np.exp(drift + diffusion * Z[t-1])
            
        return S
    
    def simulate_paths(self, n_paths: int, seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate multiple price paths
        
        Args:
            n_paths: Number of paths to simulate
            seed: Random seed for reproducibility
            
        Returns:
            Array of shape (n_paths, n_steps + 1) with simulated prices
        """
        if seed is not None:
            np.random.seed(seed)
            
        # Generate all random shocks at once for efficiency
        Z = np.random.standard_normal((n_paths, self.n_steps))
        
        # Initialize price matrix
        S = np.zeros((n_paths, self.n_steps + 1))
        S[:, 0] = self.S0
        
        # Calculate drift and diffusion
        drift = (self.mu - 0.5 * self.sigma**2) * self.dt
        diffusion = self.sigma * np.sqrt(self.dt)
        
        # Vectorized path generation
        for t in range(1, self.n_steps + 1):
            S[:, t] = S[:, t-1] * np.exp(drift + diffusion * Z[:, t-1])
            
        return S
    
    def estimate_parameters(self, prices: np.ndarray, dt: float = 1/252) -> Tuple[float, float]:
        """
        Estimate μ and σ from historical price data using MLE
        
        Args:
            prices: Historical price series
            dt: Time increment (default: 1 trading day)
            
        Returns:
            Tuple of (mu, sigma) estimates
        """
        # Calculate log returns
        log_returns = np.diff(np.log(prices))
        
        # MLE estimates
        sigma = np.std(log_returns) / np.sqrt(dt)
        mu = np.mean(log_returns) / dt + 0.5 * sigma**2
        
        return mu, sigma
    
    def get_confidence_intervals(self, n_paths: int = 10000, 
                                confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate confidence intervals from simulated paths
        
        Args:
            n_paths: Number of Monte Carlo paths
            confidence: Confidence level (default: 95%)
            
        Returns:
            Tuple of (mean_path, lower_bound, upper_bound)
        """
        paths = self.simulate_paths(n_paths)
        
        mean_path = np.mean(paths, axis=0)
        
        # Calculate percentiles for confidence intervals
        alpha = 1 - confidence
        lower_bound = np.percentile(paths, alpha/2 * 100, axis=0)
        upper_bound = np.percentile(paths, (1 - alpha/2) * 100, axis=0)
        
        return mean_path, lower_bound, upper_bound


def analytical_expectation(S0: float, mu: float, t: float) -> float:
    """
    Analytical solution for expected value: E[S_t] = S_0 * exp(μ * t)
    """
    return S0 * np.exp(mu * t)


def analytical_variance(S0: float, mu: float, sigma: float, t: float) -> float:
    """
    Analytical solution for variance: Var[S_t] = S_0² * exp(2μt) * (exp(σ²t) - 1)
    """
    return S0**2 * np.exp(2 * mu * t) * (np.exp(sigma**2 * t) - 1)