"""Quantitative finance, financial mathematics, portfolio, and statistical research library.

Educational and research software only — models and numerical outputs are NOT
investment advice and do not guarantee financial returns.
"""

from .binomial import BinomialResult, crr_option_price
from .black_scholes import BSMGreeks, BSMResult, bsm_price_and_greeks, implied_volatility
from .heston import (
    HestonMCResult,
    HestonParams,
    SmilePoint,
    heston_implied_vol_smile,
    price_european_heston_mc,
    simulate_heston_terminal_spot,
)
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
    "HestonMCResult",
    "HestonParams",
    "MonteCarloResult",
    "PortfolioMetrics",
    "SmilePoint",
    "TimeSeriesDiagnostics",
    "analyze_portfolio_returns",
    "bsm_price_and_greeks",
    "crr_option_price",
    "diagnose_return_series",
    "ewma_volatility",
    "fit_ar1_ols",
    "generate_synthetic_ar1",
    "generate_synthetic_asset_returns",
    "heston_implied_vol_smile",
    "implied_volatility",
    "price_european_heston_mc",
    "minimum_variance_weights",
    "price_european_mc",
    "simulate_gbm_paths",
    "simulate_heston_terminal_spot",
]
