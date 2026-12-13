"""Heston (1993) stochastic volatility Monte Carlo pricer & implied volatility smile diagnostics.

Mathematical Formulation
------------------------
Under the risk-neutral measure Q, spot S_t and instantaneous variance v_t follow:

    dS_t = (r - q) * S_t * dt + sqrt(v_t) * S_t * dW_t^S
    dv_t = kappa * (theta - v_t) * dt + xi * sqrt(v_t) * dW_t^v
    dW_t^S * dW_t^v = rho * dt

Numerical Discretization
------------------------
Uses Full-Truncation Euler (Lord, Koekkoek & Van Dijk, 2010) in log-spot space with
antithetic variate pairing (Z_v, Z_perp) and (-Z_v, -Z_perp):

    v_pos = max(v_t, 0)
    v_{t+dt} = v_t + kappa * (theta - v_pos) * dt + xi * sqrt(v_pos * dt) * Z_v
    ln S_{t+dt} = ln S_t + (r - q - 0.5 * v_pos) * dt + sqrt(v_pos * dt) * Z_S
    Z_S = rho * Z_v + sqrt(1 - rho^2) * Z_perp

Assumptions & Limitations
-------------------------
- Full-truncation Euler introduces small time-step discretization error that shrinks as
  n_steps increases; always monitor Feller condition (2 * kappa * theta > xi^2).
- Educational/research stochastic volatility model only — not investment advice.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .black_scholes import implied_volatility

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class HestonParams:
    """Validated parameter container for the Heston stochastic volatility model."""

    v0: float  # Initial instantaneous variance (sigma_0^2)
    kappa: float  # Mean-reversion speed of variance
    theta: float  # Long-run variance level
    xi: float  # Volatility of variance (vol-of-vol)
    rho: float  # Correlation between spot and variance Brownian motions

    def __post_init__(self) -> None:
        if self.v0 < 0.0 or self.theta < 0.0:
            raise ValueError("v0 and theta must be >= 0.")
        if self.kappa < 0.0 or self.xi < 0.0:
            raise ValueError("kappa and xi must be >= 0.")
        if not (-1.0 <= self.rho <= 1.0):
            raise ValueError(f"rho must be in [-1, 1], got {self.rho}.")

    @property
    def feller_ratio(self) -> float:
        """Ratio 2*kappa*theta / xi^2 (> 1 means Feller condition holds strictly)."""
        if self.xi == 0.0:
            return math.inf
        return (2.0 * self.kappa * self.theta) / (self.xi * self.xi)

    @property
    def feller_satisfied(self) -> bool:
        """True if 2 * kappa * theta > xi^2 (strictly positive variance process)."""
        return (2.0 * self.kappa * self.theta) > (self.xi * self.xi)


@dataclass(frozen=True)
class HestonMCResult:
    """Heston Monte Carlo option valuation result with 95% confidence bounds."""

    price: float
    standard_error: float
    ci_95_low: float
    ci_95_high: float
    n_paths: int
    n_steps: int
    feller_satisfied: bool
    seed: int


@dataclass(frozen=True)
class SmilePoint:
    """Single strike point on a Heston-implied Black-Scholes volatility smile."""

    strike: float
    moneyness: float  # K / S
    price: float
    standard_error: float
    implied_vol: float


def simulate_heston_terminal_spot(
    spot: float,
    maturity: float,
    rate: float,
    params: HestonParams,
    n_paths: int = 40_000,
    n_steps: int = 100,
    dividend_yield: float = 0.0,
    antithetic: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Simulate terminal spot S_T under full-truncation Euler Heston dynamics.

    Returns ``(s_t_primary, s_t_antithetic)`` where ``s_t_antithetic`` is ``None``
    when ``antithetic=False``.
    """
    if spot <= 0.0 or maturity <= 0.0:
        raise ValueError("spot and maturity must be > 0.")
    if n_paths < 2 or n_steps < 1:
        raise ValueError("n_paths must be >= 2 and n_steps >= 1.")

    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    sqrt_dt = math.sqrt(dt)
    rho = params.rho
    ortho = math.sqrt(max(1.0 - rho * rho, 0.0))

    n_sim = n_paths // 2 if antithetic else n_paths

    def run_half(sign: float, z_v_all: np.ndarray, z_o_all: np.ndarray) -> np.ndarray:
        log_s = np.full(n_sim, math.log(spot), dtype=np.float64)
        v = np.full(n_sim, params.v0, dtype=np.float64)
        for step in range(n_steps):
            zv = sign * z_v_all[:, step]
            zs = rho * zv + ortho * (sign * z_o_all[:, step])
            v_pos = np.maximum(v, 0.0)
            sqrt_v_dt = np.sqrt(v_pos) * sqrt_dt
            log_s += (rate - dividend_yield - 0.5 * v_pos) * dt + sqrt_v_dt * zs
            v += params.kappa * (params.theta - v_pos) * dt + params.xi * sqrt_v_dt * zv
        return np.exp(log_s)

    z_v_all = rng.standard_normal(size=(n_sim, n_steps))
    z_o_all = rng.standard_normal(size=(n_sim, n_steps))
    s_pos = run_half(1.0, z_v_all, z_o_all)
    if antithetic:
        s_neg = run_half(-1.0, z_v_all, z_o_all)
        return s_pos, s_neg
    return s_pos, None


def price_european_heston_mc(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    params: HestonParams,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    n_paths: int = 40_000,
    n_steps: int = 100,
    antithetic: bool = True,
    seed: int = 42,
) -> HestonMCResult:
    """Price a European call or put under Heston stochastic volatility via Monte Carlo."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if strike <= 0.0:
        raise ValueError("strike must be > 0.")

    s_pos, s_neg = simulate_heston_terminal_spot(
        spot=spot,
        maturity=maturity,
        rate=rate,
        params=params,
        n_paths=n_paths,
        n_steps=n_steps,
        dividend_yield=dividend_yield,
        antithetic=antithetic,
        seed=seed,
    )
    disc = math.exp(-rate * maturity)

    def payoff(s_t: np.ndarray) -> np.ndarray:
        if option_type == "call":
            return disc * np.maximum(s_t - strike, 0.0)
        return disc * np.maximum(strike - s_t, 0.0)

    if s_neg is not None:
        paired = 0.5 * (payoff(s_pos) + payoff(s_neg))
        price = float(np.mean(paired))
        std_err = float(np.std(paired, ddof=1) / math.sqrt(paired.size))
        eff_paths = int(paired.size * 2)
    else:
        vals = payoff(s_pos)
        price = float(np.mean(vals))
        std_err = float(np.std(vals, ddof=1) / math.sqrt(vals.size))
        eff_paths = int(vals.size)

    half_width = 1.959963984540054 * std_err
    return HestonMCResult(
        price=price,
        standard_error=std_err,
        ci_95_low=price - half_width,
        ci_95_high=price + half_width,
        n_paths=eff_paths,
        n_steps=n_steps,
        feller_satisfied=params.feller_satisfied,
        seed=seed,
    )


def heston_implied_vol_smile(
    spot: float,
    strikes: Sequence[float],
    maturity: float,
    rate: float,
    params: HestonParams,
    dividend_yield: float = 0.0,
    n_paths: int = 50_000,
    n_steps: int = 100,
    seed: int = 42,
) -> list[SmilePoint]:
    """Compute Heston European prices and BSM implied volatilities across a strike grid.

    Uses common random numbers across all strikes for smooth smile estimation and prices
    OTM options (puts for K < F, calls for K >= F) for numerical stability in IV inversion.
    """
    s_pos, s_neg = simulate_heston_terminal_spot(
        spot=spot,
        maturity=maturity,
        rate=rate,
        params=params,
        n_paths=n_paths,
        n_steps=n_steps,
        dividend_yield=dividend_yield,
        antithetic=True,
        seed=seed,
    )
    assert s_neg is not None
    disc = math.exp(-rate * maturity)
    forward = spot * math.exp((rate - dividend_yield) * maturity)

    points: list[SmilePoint] = []
    for k in strikes:
        opt_type: OptionType = "put" if k < forward else "call"
        if opt_type == "call":
            p_pos = disc * np.maximum(s_pos - k, 0.0)
            p_neg = disc * np.maximum(s_neg - k, 0.0)
        else:
            p_pos = disc * np.maximum(k - s_pos, 0.0)
            p_neg = disc * np.maximum(k - s_neg, 0.0)
        paired = 0.5 * (p_pos + p_neg)
        price = float(np.mean(paired))
        se = float(np.std(paired, ddof=1) / math.sqrt(paired.size))
        iv = implied_volatility(
            market_price=price,
            spot=spot,
            strike=float(k),
            maturity=maturity,
            rate=rate,
            option_type=opt_type,
            dividend_yield=dividend_yield,
        )
        points.append(
            SmilePoint(
                strike=float(k),
                moneyness=float(k) / spot,
                price=price,
                standard_error=se,
                implied_vol=iv,
            )
        )
    return points
