"""Monte Carlo option pricing and Geometric Brownian Motion (GBM) path simulation.

Mathematical Formulation
------------------------
Exact log-space transition under risk-neutral GBM (zero discretization bias):

    S_{t+dt} = S_t * exp((r - q - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z),  Z ~ N(0, 1)

Antithetic variates pair ``Z`` with ``-Z`` to reduce estimator variance for monotone payoffs.
Estimator standard error decays as O(1 / sqrt(n_paths)).

Assumptions & Limitations
-------------------------
- Constant parameters ``r``, ``q``, ``sigma``; no jumps or stochastic volatility.
- Always supply an explicit ``seed`` for reproducible research runs.
- Educational/research simulation only; not investment advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class MonteCarloResult:
    """Monte Carlo valuation estimate with sampling uncertainty bounds."""

    price: float
    standard_error: float
    ci_95_low: float
    ci_95_high: float
    n_paths: int
    antithetic: bool
    seed: int


def simulate_gbm_paths(
    spot: float,
    drift: float,
    volatility: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    seed: int = 42,
) -> np.ndarray:
    """Simulate exact log-space GBM paths of shape ``(n_paths, n_steps + 1)``."""
    if spot <= 0.0 or volatility <= 0.0 or maturity <= 0.0:
        raise ValueError("spot, volatility, and maturity must be > 0.")
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be >= 1.")

    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    z = rng.standard_normal(size=(n_paths, n_steps))
    increments = (drift - 0.5 * volatility * volatility) * dt + volatility * math.sqrt(dt) * z
    log_paths = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    log_paths[:, 0] = math.log(spot)
    log_paths[:, 1:] = log_paths[:, [0]] + np.cumsum(increments, axis=1)
    return np.exp(log_paths)


def price_european_mc(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    n_paths: int = 50_000,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    antithetic: bool = True,
    seed: int = 42,
) -> MonteCarloResult:
    """Estimate European call/put price via exact terminal GBM Monte Carlo simulation."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if spot <= 0.0 or strike <= 0.0 or maturity <= 0.0 or volatility <= 0.0:
        raise ValueError("spot, strike, maturity, and volatility must be > 0.")
    if n_paths < 2:
        raise ValueError("n_paths must be >= 2.")

    rng = np.random.default_rng(seed)
    drift_term = (rate - dividend_yield - 0.5 * volatility * volatility) * maturity
    diff_term = volatility * math.sqrt(maturity)
    disc = math.exp(-rate * maturity)

    def payoff(z_draws: np.ndarray) -> np.ndarray:
        s_t = spot * np.exp(drift_term + diff_term * z_draws)
        if option_type == "call":
            return disc * np.maximum(s_t - strike, 0.0)
        return disc * np.maximum(strike - s_t, 0.0)

    if antithetic:
        half = n_paths // 2
        z = rng.standard_normal(size=half)
        paired_samples = 0.5 * (payoff(z) + payoff(-z))
        mean_val = float(np.mean(paired_samples))
        std_err = float(np.std(paired_samples, ddof=1) / math.sqrt(half))
        effective_paths = half * 2
    else:
        z = rng.standard_normal(size=n_paths)
        samples = payoff(z)
        mean_val = float(np.mean(samples))
        std_err = float(np.std(samples, ddof=1) / math.sqrt(n_paths))
        effective_paths = n_paths

    half_width = 1.959963984540054 * std_err
    return MonteCarloResult(
        price=mean_val,
        standard_error=std_err,
        ci_95_low=mean_val - half_width,
        ci_95_high=mean_val + half_width,
        n_paths=effective_paths,
        antithetic=antithetic,
        seed=seed,
    )
