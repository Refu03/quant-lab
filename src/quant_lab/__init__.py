"""Quantitative finance, financial mathematics, portfolio, and statistical research library.

Educational and research software only — models and numerical outputs are NOT
investment advice and do not guarantee financial returns.
"""

from .binomial import BinomialResult, crr_option_price
from .black_scholes import BSMGreeks, BSMResult, bsm_price_and_greeks, implied_volatility
from .monte_carlo import MonteCarloResult, price_european_mc, simulate_gbm_paths
from .portfolio import (
    PortfolioMetrics,
    analyze_portfolio_returns,
    generate_synthetic_asset_returns,
    minimum_variance_weights,
)
from .timeseries import (
    AR1Estimate,
    TimeSeriesDiagnostics,
    diagnose_return_series,
    ewma_volatility,
    fit_ar1_ols,
    generate_synthetic_ar1,
)

__all__ = [
    "AR1Estimate",
    "BSMGreeks",
    "BSMResult",
    "BinomialResult",
    "MonteCarloResult",
    "PortfolioMetrics",
    "TimeSeriesDiagnostics",
    "analyze_portfolio_returns",
    "bsm_price_and_greeks",
    "crr_option_price",
    "diagnose_return_series",
    "ewma_volatility",
    "fit_ar1_ols",
    "generate_synthetic_ar1",
    "generate_synthetic_asset_returns",
    "implied_volatility",
    "minimum_variance_weights",
    "price_european_mc",
    "simulate_gbm_paths",
]
