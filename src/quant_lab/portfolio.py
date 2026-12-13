"""Portfolio risk, performance analytics, and minimum-variance allocation.

Conventions & Units
-------------------
- Input returns are simple periodic returns (e.g., daily decimal returns: 0.01 = +1%).
- Default annualization uses ``periods_per_year = 252`` trading days.
- Value at Risk (VaR) and Conditional VaR (CVaR / Expected Shortfall) are reported as
  positive loss magnitudes at confidence level ``alpha`` (default 95%).

Assumptions & Limitations
-------------------------
- Sample covariance and historical VaR are sensitive to estimation error, regime shifts,
  and non-stationarity. Parametric Gaussian VaR underestimates fat-tailed losses.
- Educational/research analytics only; NOT financial or investment advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


@dataclass(frozen=True)
class PortfolioMetrics:
    """Summary risk and return metrics for a periodic return stream."""

    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    historical_var_95: float
    historical_cvar_95: float
    parametric_var_95: float
    observations: int


def generate_synthetic_asset_returns(
    n_days: int = 504,
    n_assets: int = 4,
    seed: int = 123,
) -> pd.DataFrame:
    """Generate a reproducible correlated synthetic daily return DataFrame for research/testing."""
    if n_days < 30 or n_assets < 2:
        raise ValueError("n_days must be >= 30 and n_assets >= 2.")

    rng = np.random.default_rng(seed)
    base_vols = np.linspace(0.008, 0.018, n_assets)
    corr = np.full((n_assets, n_assets), 0.35, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(base_vols, base_vols) * corr
    daily_means = np.linspace(0.0002, 0.00045, n_assets)

    draws = rng.multivariate_normal(mean=daily_means, cov=cov, size=n_days)
    columns = [f"Asset_{i + 1}" for i in range(n_assets)]
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    return pd.DataFrame(draws, index=dates, columns=columns)


def analyze_portfolio_returns(
    returns: np.ndarray | pd.Series,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = 252,
    alpha: float = 0.95,
) -> PortfolioMetrics:
    """Compute core annualized performance and tail-risk metrics from periodic simple returns."""
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("returns must be a 1D array with at least 2 observations.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contains NaN or infinite values.")
    if not (0.5 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0.5, 1.0), got {alpha}")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be >= 1.")

    mean_p = float(np.mean(arr))
    std_p = float(np.std(arr, ddof=1))
    rf_p = risk_free_rate_annual / periods_per_year

    wealth = np.cumprod(1.0 + arr)
    total_growth = float(wealth[-1])
    if total_growth <= 0.0:
        ann_ret = -1.0
    else:
        ann_ret = total_growth ** (periods_per_year / arr.size) - 1.0

    ann_vol = std_p * math.sqrt(periods_per_year)
    sharpe = (
        ((mean_p - rf_p) / std_p) * math.sqrt(periods_per_year) if std_p > 0.0 else 0.0
    )

    downside_diff = np.minimum(arr - rf_p, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff**2)))
    sortino = (
        ((mean_p - rf_p) / downside_dev) * math.sqrt(periods_per_year)
        if downside_dev > 0.0
        else 0.0
    )

    running_max = np.maximum.accumulate(wealth)
    drawdowns = (wealth / running_max) - 1.0
    max_dd = float(abs(np.min(drawdowns)))

    q_level = 1.0 - alpha
    quantile_ret = float(np.quantile(arr, q_level))
    hist_var = max(-quantile_ret, 0.0)
    tail_losses = arr[arr <= quantile_ret]
    hist_cvar = max(-float(np.mean(tail_losses)), 0.0) if tail_losses.size > 0 else hist_var

    z_q = float(norm.ppf(q_level))
    param_var = max(-(mean_p + z_q * std_p), 0.0)

    return PortfolioMetrics(
        annualized_return=float(ann_ret),
        annualized_volatility=float(ann_vol),
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        max_drawdown=max_dd,
        historical_var_95=float(hist_var),
        historical_cvar_95=float(hist_cvar),
        parametric_var_95=float(param_var),
        observations=int(arr.size),
    )


def minimum_variance_weights(
    cov_matrix: np.ndarray,
    long_only: bool = True,
) -> np.ndarray:
    """Compute global minimum-variance portfolio weights subject to sum(w) = 1."""
    cov = np.asarray(cov_matrix, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] < 2:
        raise ValueError("cov_matrix must be a square 2D array with at least 2 assets.")
    if not np.allclose(cov, cov.T, atol=1e-10):
        raise ValueError("cov_matrix must be symmetric.")

    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n, dtype=np.float64)
    bounds = [(0.0, 1.0)] * n if long_only else None
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    res = minimize(
        fun=lambda w: float(w @ cov @ w),
        x0=w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Minimum-variance optimization failed: {res.message}")
    return np.asarray(res.x, dtype=np.float64)
