"""
Monte Carlo Methods for Option Pricing
Implements various option pricing techniques using Monte Carlo simulation
"""

import numpy as np
from typing import Tuple
from .gbm import GeometricBrownianMotion


class MonteCarloOptionPricer:
    """
    Price options using Monte Carlo simulation with GBM
    """
    
    def __init__(self, S0: float, K: float, T: float, r: float, sigma: float):
        """
        Args:
            S0: Current stock price
            K: Strike price
            T: Time to maturity (years)
            r: Risk-free rate
            sigma: Volatility
        """
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        
    def price_european_call(self, n_simulations: int = 100000, 
                           n_steps: int = 252) -> Tuple[float, float]:
        """
        Price European call option using Monte Carlo
        
        Payoff: max(S_T - K, 0)
        
        Args:
            n_simulations: Number of Monte Carlo paths
            n_steps: Number of time steps
            
        Returns:
            Tuple of (option_price, standard_error)
        """
        dt = self.T / n_steps
        
        # Use risk-neutral measure: drift = r
        gbm = GeometricBrownianMotion(self.S0, self.r, self.sigma, self.T, dt)
        paths = gbm.simulate_paths(n_simulations)
        
        # Terminal stock prices
        S_T = paths[:, -1]
        
        # Call payoffs
        payoffs = np.maximum(S_T - self.K, 0)
        
        # Discount to present value
        option_price = np.exp(-self.r * self.T) * np.mean(payoffs)
        
        # Standard error for confidence interval
        standard_error = np.std(payoffs) / np.sqrt(n_simulations) * np.exp(-self.r * self.T)
        
        return option_price, standard_error
    
    def price_european_put(self, n_simulations: int = 100000,
                          n_steps: int = 252) -> Tuple[float, float]:
        """
        Price European put option using Monte Carlo
        
        Payoff: max(K - S_T, 0)
        """
        dt = self.T / n_steps
        
        gbm = GeometricBrownianMotion(self.S0, self.r, self.sigma, self.T, dt)
        paths = gbm.simulate_paths(n_simulations)
        
        S_T = paths[:, -1]
        payoffs = np.maximum(self.K - S_T, 0)
        
        option_price = np.exp(-self.r * self.T) * np.mean(payoffs)
        standard_error = np.std(payoffs) / np.sqrt(n_simulations) * np.exp(-self.r * self.T)
        
        return option_price, standard_error
    
    def price_asian_call(self, n_simulations: int = 100000,
                        n_steps: int = 252) -> Tuple[float, float]:
        """
        Price Asian (arithmetic average) call option
        
        Payoff: max(A_T - K, 0) where A_T = average of stock prices
        
        Asian options are path-dependent and cannot be priced analytically
        """
        dt = self.T / n_steps
        
        gbm = GeometricBrownianMotion(self.S0, self.r, self.sigma, self.T, dt)
        paths = gbm.simulate_paths(n_simulations)
        
        # Calculate arithmetic average for each path
        A_T = np.mean(paths, axis=1)
        
        payoffs = np.maximum(A_T - self.K, 0)
        
        option_price = np.exp(-self.r * self.T) * np.mean(payoffs)
        standard_error = np.std(payoffs) / np.sqrt(n_simulations) * np.exp(-self.r * self.T)
        
        return option_price, standard_error
    
    def calculate_greeks(self, n_simulations: int = 100000,
                        epsilon: float = 0.01) -> dict:
        """
        Calculate option Greeks using finite differences
        
        Delta: ∂V/∂S (sensitivity to stock price)
        Gamma: ∂²V/∂S² (rate of change of delta)
        Vega: ∂V/∂σ (sensitivity to volatility)
        Theta: ∂V/∂t (time decay)
        Rho: ∂V/∂r (sensitivity to interest rate)
        
        Args:
            n_simulations: Number of MC simulations
            epsilon: Finite difference step size
            
        Returns:
            Dictionary of Greek values
        """
        # Base price
        V0, _ = self.price_european_call(n_simulations)
        
        # Delta: bump stock price
        pricer_up = MonteCarloOptionPricer(
            self.S0 + epsilon, self.K, self.T, self.r, self.sigma
        )
        V_up, _ = pricer_up.price_european_call(n_simulations)
        delta = (V_up - V0) / epsilon
        
        # Gamma: second derivative
        pricer_down = MonteCarloOptionPricer(
            self.S0 - epsilon, self.K, self.T, self.r, self.sigma
        )
        V_down, _ = pricer_down.price_european_call(n_simulations)
        gamma = (V_up - 2*V0 + V_down) / (epsilon**2)
        
        # Vega: bump volatility
        pricer_vega = MonteCarloOptionPricer(
            self.S0, self.K, self.T, self.r, self.sigma + epsilon
        )
        V_vega, _ = pricer_vega.price_european_call(n_simulations)
        vega = (V_vega - V0) / epsilon
        
        # Theta: bump time (negative because decreasing time)
        pricer_theta = MonteCarloOptionPricer(
            self.S0, self.K, self.T - epsilon/365, self.r, self.sigma
        )
        V_theta, _ = pricer_theta.price_european_call(n_simulations)
        theta = (V_theta - V0) / (epsilon/365)
        
        # Rho: bump interest rate
        pricer_rho = MonteCarloOptionPricer(
            self.S0, self.K, self.T, self.r + epsilon, self.sigma
        )
        V_rho, _ = pricer_rho.price_european_call(n_simulations)
        rho = (V_rho - V0) / epsilon
        
        return {
            'delta': delta,
            'gamma': gamma,
            'vega': vega,
            'theta': theta,
            'rho': rho
        }


def black_scholes_call(S0: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Analytical Black-Scholes formula for European call
    Used to validate Monte Carlo results
    """
    from scipy.stats import norm
    
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    call_price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    
    return call_price


def black_scholes_put(S0: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Analytical Black-Scholes formula for European put
    """
    from scipy.stats import norm
    
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    
    return put_price