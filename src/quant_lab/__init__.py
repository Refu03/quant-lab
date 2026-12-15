"""Quantitative finance, financial mathematics, portfolio, and statistical research library.

Educational and research software only — models and numerical outputs are NOT
investment advice and do not guarantee financial returns.
"""

from .binomial import BinomialResult, crr_option_price
from .black_scholes import BSMGreeks, BSMResult, bsm_price_and_greeks, implied_volatility
from .garch import (
    GARCH11FitResult,
    KupiecTestResult,
    VaRBacktestResult,
    backtest_garch_var,
    filter_garch11_variance,
    fit_garch11_mle,
    kupiec_pof_test,
    simulate_garch11,
)
from .heston import (
    HestonMCResult,
    HestonParams,
    SmilePoint,
    heston_implied_vol_smile,
    price_european_heston_mc,
    simulate_heston_terminal_spot,
)
from .monte_carlo import MonteCarloResult, price_european_mc, simulate_gbm_paths
from .pde import PDEResult, price_option_crank_nicolson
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
    "GARCH11FitResult",
    "HestonMCResult",
    "HestonParams",
    "KupiecTestResult",
    "MonteCarloResult",
    "PDEResult",
    "PortfolioMetrics",
    "SmilePoint",
    "TimeSeriesDiagnostics",
    "VaRBacktestResult",
    "analyze_portfolio_returns",
    "backtest_garch_var",
    "bsm_price_and_greeks",
    "crr_option_price",
    "diagnose_return_series",
    "ewma_volatility",
    "filter_garch11_variance",
    "fit_ar1_ols",
    "fit_garch11_mle",
    "generate_synthetic_ar1",
    "generate_synthetic_asset_returns",
    "heston_implied_vol_smile",
    "implied_volatility",
    "kupiec_pof_test",
    "minimum_variance_weights",
    "price_european_heston_mc",
    "price_european_mc",
    "price_option_crank_nicolson",
    "simulate_garch11",
    "simulate_gbm_paths",
    "simulate_heston_terminal_spot",
]
