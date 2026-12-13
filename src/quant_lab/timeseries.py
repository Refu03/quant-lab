"""Statistical and time-series econometrics diagnostics for financial return series.

Capabilities
------------
- Sample moments (mean, std, skewness, excess kurtosis) and Jarque-Bera normality test
- Sample autocorrelation function (ACF) and Box-Pierce / Ljung-Box style Q-statistic
- Ordinary Least Squares AR(1) estimation with standard errors and R^2
- RiskMetrics-style EWMA conditional volatility estimator (no look-ahead leakage)

Assumptions & Limitations
-------------------------
- Assumes chronologically ordered, uniformly spaced observations without look-ahead.
- Asymptotic p-values (Jarque-Bera, Ljung-Box) assume sufficiently large sample sizes.
- Educational/research econometrics only; not investment advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, jarque_bera, kurtosis, skew


@dataclass(frozen=True)
class TimeSeriesDiagnostics:
    """Distributional and serial-dependence diagnostics for a 1D time series."""

    n_obs: int
    mean: float
    std: float
    skewness: float
    excess_kurtosis: float
    jarque_bera_stat: float
    jarque_bera_pvalue: float
    acf_lags: tuple[float, ...]
    ljung_box_stat: float
    ljung_box_pvalue: float


@dataclass(frozen=True)
class AR1Estimate:
    """OLS parameter estimates and standard errors for y_t = alpha + phi * y_{t-1} + eps_t."""

    alpha: float
    phi: float
    alpha_se: float
    phi_se: float
    r_squared: float
    residual_std: float
    n_obs: int


def generate_synthetic_ar1(
    n_obs: int = 1000,
    alpha: float = 0.0,
    phi: float = 0.4,
    sigma: float = 0.01,
    seed: int = 7,
) -> np.ndarray:
    """Generate a stationary synthetic AR(1) series with deterministic RNG seed."""
    if n_obs < 10:
        raise ValueError("n_obs must be >= 10.")
    if abs(phi) >= 1.0:
        raise ValueError(f"Stationary AR(1) requires |phi| < 1, got {phi}.")
    if sigma <= 0.0:
        raise ValueError("sigma must be > 0.")

    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, sigma, size=n_obs)
    y = np.zeros(n_obs, dtype=np.float64)
    y[0] = alpha / (1.0 - phi) + eps[0]
    for t in range(1, n_obs):
        y[t] = alpha + phi * y[t - 1] + eps[t]
    return y


def diagnose_return_series(series: np.ndarray, max_lag: int = 5) -> TimeSeriesDiagnostics:
    """Compute moments, Jarque-Bera normality test, sample ACF, and Ljung-Box Q statistic."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1 or arr.size <= max_lag + 2:
        raise ValueError("series must be 1D with length > max_lag + 2.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("series contains NaN or infinite values.")
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1.")

    n = arr.size
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1))
    centered = arr - mean_val
    denom = float(np.dot(centered, centered))

    acf_list: list[float] = []
    q_stat = 0.0
    for lag in range(1, max_lag + 1):
        rho_k = float(np.dot(centered[lag:], centered[:-lag]) / denom) if denom > 0.0 else 0.0
        acf_list.append(rho_k)
        q_stat += (rho_k * rho_k) / (n - lag)
    q_stat *= n * (n + 2)
    q_pval = float(1.0 - chi2.cdf(q_stat, df=max_lag))

    jb_res = jarque_bera(arr)
    return TimeSeriesDiagnostics(
        n_obs=int(n),
        mean=mean_val,
        std=std_val,
        skewness=float(skew(arr, bias=False)),
        excess_kurtosis=float(kurtosis(arr, fisher=True, bias=False)),
        jarque_bera_stat=float(jb_res.statistic),
        jarque_bera_pvalue=float(jb_res.pvalue),
        acf_lags=tuple(acf_list),
        ljung_box_stat=float(q_stat),
        ljung_box_pvalue=q_pval,
    )


def fit_ar1_ols(series: np.ndarray) -> AR1Estimate:
    """Estimate y_t = alpha + phi * y_{t-1} + eps_t via OLS without look-ahead."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 5:
        raise ValueError("series must be 1D with at least 5 observations.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("series contains NaN or infinite values.")

    y_lag = arr[:-1]
    y_curr = arr[1:]
    n = y_curr.size
    x = np.column_stack([np.ones(n, dtype=np.float64), y_lag])

    beta, *_ = np.linalg.lstsq(x, y_curr, rcond=None)
    fitted = x @ beta
    residuals = y_curr - fitted
    dof = n - 2
    s2 = float(np.dot(residuals, residuals) / dof)
    cov_beta = s2 * np.linalg.inv(x.T @ x)
    se = np.sqrt(np.diag(cov_beta))

    ss_tot = float(np.sum((y_curr - np.mean(y_curr)) ** 2))
    r2 = 1.0 - float(np.dot(residuals, residuals)) / ss_tot if ss_tot > 0.0 else 0.0

    return AR1Estimate(
        alpha=float(beta[0]),
        phi=float(beta[1]),
        alpha_se=float(se[0]),
        phi_se=float(se[1]),
        r_squared=float(r2),
        residual_std=math.sqrt(s2),
        n_obs=int(n),
    )


def ewma_volatility(
    returns: np.ndarray,
    decay: float = 0.94,
    periods_per_year: int = 252,
) -> np.ndarray:
    """Compute causal RiskMetrics EWMA annualized volatility (strictly no look-ahead)."""
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("returns must be 1D with at least 2 observations.")
    if not (0.0 < decay < 1.0):
        raise ValueError(f"decay must be in (0, 1), got {decay}")

    variances = np.empty(arr.size, dtype=np.float64)
    variances[0] = arr[0] * arr[0]
    for t in range(1, arr.size):
        variances[t] = decay * variances[t - 1] + (1.0 - decay) * (arr[t - 1] * arr[t - 1])
    return np.sqrt(variances * periods_per_year)
