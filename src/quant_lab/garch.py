"""GARCH(1,1) Quasi-Maximum Likelihood estimation & Kupiec POF Value-at-Risk backtesting.

Mathematical Formulation
------------------------
Mean-adjusted return innovations e_t = r_t - mu follow a conditional variance recursion:

    sigma_t^2 = omega + alpha * e_{t-1}^2 + beta * sigma_{t-1}^2

Subject to positivity and covariance stationarity:

    omega > 0,   alpha >= 0,   beta >= 0,   alpha + beta < 1

Gaussian Quasi-Maximum Likelihood (QML) minimizes the negative log-likelihood:

    -ell(omega, alpha, beta) = 0.5 * sum_t [ ln(2*pi) + ln(sigma_t^2) + e_t^2 / sigma_t^2 ]

Kupiec (1995) Proportion of Failures (POF) Likelihood-Ratio Test:
Given N out-of-sample observations, x VaR exceedances, nominal tail probability p = 1 - c,
and observed exceedance rate p_hat = x / N:

    LR_POF = -2 * ln( [ (1 - p)^(N - x) * p^x ] / [ (1 - p_hat)^(N - x) * p_hat^x ] ) ~ chi^2_1

Assumptions & Limitations
-------------------------
- Conditional variance filtering is strictly causal (sigma_t^2 depends only on r_{0..t-1}).
- Parametric normal VaR may underestimate extreme fat-tailed losses compared to Student-t.
- Educational/research econometrics only — not financial or investment advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, norm


@dataclass(frozen=True)
class GARCH11FitResult:
    """Estimated GARCH(1,1) parameters, diagnostics, and strictly causal conditional volatility."""

    mean: float
    omega: float
    alpha: float
    beta: float
    persistence: float
    unconditional_vol_annualized: float
    log_likelihood: float
    aic: float
    bic: float
    converged: bool
    conditional_vol_annualized: np.ndarray


@dataclass(frozen=True)
class KupiecTestResult:
    """Kupiec (1995) Proportion of Failures (POF) VaR backtest statistic."""

    n_obs: int
    n_exceedances: int
    expected_exceedances: float
    observed_rate: float
    nominal_rate: float
    lr_stat: float
    p_value: float
    reject_at_5pct: bool


@dataclass(frozen=True)
class VaRBacktestResult:
    """Out-of-sample / causal GARCH(1,1) parametric VaR backtest bundle."""

    confidence_level: float
    fit: GARCH11FitResult
    var_series: np.ndarray  # Positive loss threshold (exceedance when return < -var_t)
    exceedances: np.ndarray  # Boolean array of VaR breaches
    kupiec: KupiecTestResult


def simulate_garch11(
    n_obs: int = 1500,
    omega: float = 1e-6,
    alpha: float = 0.08,
    beta: float = 0.90,
    mean: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a stationary synthetic GARCH(1,1) return series and true conditional std."""
    if n_obs < 50:
        raise ValueError("n_obs must be >= 50.")
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 1.0:
        raise ValueError("Require omega > 0, alpha >= 0, beta >= 0, and alpha + beta < 1.")

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(size=n_obs)
    uncond_var = omega / (1.0 - alpha - beta)

    returns = np.empty(n_obs, dtype=np.float64)
    variances = np.empty(n_obs, dtype=np.float64)
    variances[0] = uncond_var
    returns[0] = mean + math.sqrt(variances[0]) * z[0]

    for t in range(1, n_obs):
        prev_eps = returns[t - 1] - mean
        variances[t] = omega + alpha * (prev_eps * prev_eps) + beta * variances[t - 1]
        returns[t] = mean + math.sqrt(variances[t]) * z[t]

    return returns, np.sqrt(variances)


def filter_garch11_variance(
    innovations: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    initial_variance: float | None = None,
) -> np.ndarray:
    """Compute strictly causal conditional variances sigma_t^2 (zero look-ahead bias)."""
    eps = np.asarray(innovations, dtype=np.float64)
    if eps.ndim != 1 or eps.size < 2:
        raise ValueError("innovations must be 1D with at least 2 observations.")
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0:
        raise ValueError("omega must be > 0 and alpha, beta >= 0.")

    n = eps.size
    variances = np.empty(n, dtype=np.float64)
    if initial_variance is not None and initial_variance > 0.0:
        variances[0] = float(initial_variance)
    elif (alpha + beta) < 1.0:
        variances[0] = omega / (1.0 - alpha - beta)
    else:
        variances[0] = max(float(np.var(eps[: min(n, 20)])), 1e-10)

    eps_sq = eps * eps
    for t in range(1, n):
        variances[t] = max(omega + alpha * eps_sq[t - 1] + beta * variances[t - 1], 1e-12)
    return variances


def fit_garch11_mle(
    returns: np.ndarray,
    periods_per_year: int = 252,
    demean: bool = True,
) -> GARCH11FitResult:
    """Estimate stationary GARCH(1,1) parameters via Gaussian Quasi-Maximum Likelihood."""
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 30:
        raise ValueError("returns must be 1D with at least 30 observations.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contains NaN or infinite values.")

    mu = float(np.mean(arr)) if demean else 0.0
    eps = arr - mu
    sample_var = float(np.var(eps, ddof=1))
    if sample_var <= 0.0:
        raise ValueError("returns must have strictly positive variance.")

    # Scale innovations to unit variance for numerically well-conditioned SLSQP optimization
    scale = math.sqrt(sample_var)
    scaled_eps = eps / scale
    n = scaled_eps.size
    eps_sq = scaled_eps * scaled_eps

    def neg_log_lik(theta: np.ndarray) -> float:
        w, a, b = float(theta[0]), float(theta[1]), float(theta[2])
        if w <= 1e-9 or a < 0.0 or b < 0.0 or (a + b) >= 0.9995:
            return 1e12
        var_t = np.empty(n, dtype=np.float64)
        var_t[0] = 1.0  # Standardized unconditional variance
        for t in range(1, n):
            var_t[t] = w + a * eps_sq[t - 1] + b * var_t[t - 1]
            if var_t[t] <= 1e-12:
                return 1e12
        return float(0.5 * np.sum(np.log(2.0 * math.pi) + np.log(var_t) + eps_sq / var_t))

    x0 = np.array([0.05, 0.08, 0.87], dtype=np.float64)
    bounds = [(1e-7, 2.0), (1e-6, 0.6), (1e-6, 0.995)]
    constraints = [{"type": "ineq", "fun": lambda x: 0.999 - (x[1] + x[2])}]

    res = minimize(
        neg_log_lik,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 300},
    )

    w_s, alpha_hat, beta_hat = float(res.x[0]), float(res.x[1]), float(res.x[2])
    omega_hat = w_s * sample_var
    persistence = alpha_hat + beta_hat
    uncond_var = omega_hat / max(1.0 - persistence, 1e-6)

    cond_var = filter_garch11_variance(
        eps, omega=omega_hat, alpha=alpha_hat, beta=beta_hat, initial_variance=sample_var
    )
    ll = float(-0.5 * np.sum(np.log(2.0 * math.pi) + np.log(cond_var) + (eps * eps) / cond_var))
    k_params = 4 if demean else 3
    aic = 2.0 * k_params - 2.0 * ll
    bic = k_params * math.log(n) - 2.0 * ll

    return GARCH11FitResult(
        mean=mu,
        omega=omega_hat,
        alpha=alpha_hat,
        beta=beta_hat,
        persistence=persistence,
        unconditional_vol_annualized=math.sqrt(uncond_var * periods_per_year),
        log_likelihood=ll,
        aic=aic,
        bic=bic,
        converged=bool(res.success),
        conditional_vol_annualized=np.sqrt(cond_var * periods_per_year),
    )


def kupiec_pof_test(exceedances: np.ndarray, confidence_level: float = 0.95) -> KupiecTestResult:
    """Run Kupiec (1995) Proportion of Failures (POF) test for VaR unconditional coverage."""
    exc = np.asarray(exceedances, dtype=bool)
    if exc.ndim != 1 or exc.size < 10:
        raise ValueError("exceedances must be a 1D boolean array with at least 10 observations.")
    if not (0.5 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0.5, 1.0), got {confidence_level}.")

    n = int(exc.size)
    x = int(np.sum(exc))
    p = 1.0 - confidence_level
    p_hat = x / n

    log_l_null = (n - x) * math.log(1.0 - p) + x * math.log(p)
    if x == 0:
        log_l_alt = 0.0
    elif x == n:
        log_l_alt = 0.0
    else:
        log_l_alt = (n - x) * math.log(1.0 - p_hat) + x * math.log(p_hat)

    lr_stat = max(-2.0 * (log_l_null - log_l_alt), 0.0)
    p_val = float(1.0 - chi2.cdf(lr_stat, df=1))

    return KupiecTestResult(
        n_obs=n,
        n_exceedances=x,
        expected_exceedances=n * p,
        observed_rate=p_hat,
        nominal_rate=p,
        lr_stat=lr_stat,
        p_value=p_val,
        reject_at_5pct=p_val < 0.05,
    )


def backtest_garch_var(
    returns: np.ndarray,
    confidence_level: float = 0.95,
    train_fraction: float = 0.5,
    periods_per_year: int = 252,
) -> VaRBacktestResult:
    """Fit GARCH(1,1) on training split and backtest strictly causal out-of-sample VaR."""
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 100:
        raise ValueError("returns must be 1D with at least 100 observations.")
    if not (0.2 <= train_fraction <= 0.8):
        raise ValueError(f"train_fraction must be in [0.2, 0.8], got {train_fraction}.")

    split_idx = int(arr.size * train_fraction)
    train_ret = arr[:split_idx]
    test_ret = arr[split_idx:]

    fit = fit_garch11_mle(train_ret, periods_per_year=periods_per_year, demean=True)

    # Filter strictly causally across full series using training-only parameters
    full_eps = arr - fit.mean
    init_var = float(np.var(train_ret - fit.mean, ddof=1))
    full_var = filter_garch11_variance(
        full_eps, omega=fit.omega, alpha=fit.alpha, beta=fit.beta, initial_variance=init_var
    )
    test_sigma = np.sqrt(full_var[split_idx:])

    z_crit = float(norm.ppf(1.0 - confidence_level))  # Negative quantile (e.g. -1.6449)
    var_series = -(fit.mean + z_crit * test_sigma)
    exceedances = test_ret < (-var_series)
    kupiec = kupiec_pof_test(exceedances, confidence_level=confidence_level)

    return VaRBacktestResult(
        confidence_level=confidence_level,
        fit=fit,
        var_series=var_series,
        exceedances=exceedances,
        kupiec=kupiec,
    )
