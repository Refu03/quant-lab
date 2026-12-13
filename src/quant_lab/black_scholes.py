"""Black-Scholes-Merton (BSM) European option pricing, analytical Greeks, and implied volatility.

Mathematical Formulation
------------------------
Under risk-neutral geometric Brownian motion with continuous dividend yield ``q``:

    dS_t = (r - q) S_t dt + sigma S_t dW_t

For a European option with spot ``S > 0``, strike ``K > 0``, time to maturity ``T >= 0`` (years),
continuously compounded risk-free rate ``r`` (per year), dividend yield ``q`` (per year), and
volatility ``sigma > 0`` (per sqrt(year)):

    d1 = [ln(S / K) + (r - q + 0.5 * sigma^2) * T] / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    Call = S * exp(-q * T) * N(d1) - K * exp(-r * T) * N(d2)
    Put  = K * exp(-r * T) * N(-d2) - S * exp(-q * T) * N(-d1)

Assumptions & Limitations
-------------------------
- Frictionless, liquid markets with constant ``r``, ``q``, and ``sigma`` (no volatility smile/skew,
  no jumps, no transaction costs, continuous hedging).
- European exercise only (no early exercise premium).
- Educational/research model only; not investment or trading advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from scipy.optimize import brentq
from scipy.stats import norm

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class BSMGreeks:
    """Analytical Black-Scholes-Merton sensitivities (annualized time units)."""

    delta: float
    gamma: float
    vega: float  # dV / d(sigma) per 1.00 (100 percentage points) change in volatility
    theta: float  # dV / dt per calendar year (typically negative for long options)
    rho: float  # dV / dr per 1.00 change in interest rate


@dataclass(frozen=True)
class BSMResult:
    """European option price and Greeks under Black-Scholes-Merton."""

    price: float
    option_type: OptionType
    greeks: BSMGreeks
    d1: float | None
    d2: float | None


def _validate_bsm_inputs(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float,
    option_type: str,
) -> None:
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if not (math.isfinite(spot) and spot > 0.0):
        raise ValueError(f"spot must be finite and > 0, got {spot}")
    if not (math.isfinite(strike) and strike > 0.0):
        raise ValueError(f"strike must be finite and > 0, got {strike}")
    if not (math.isfinite(maturity) and maturity >= 0.0):
        raise ValueError(f"maturity must be finite and >= 0, got {maturity}")
    if not (math.isfinite(volatility) and volatility > 0.0):
        raise ValueError(f"volatility must be finite and > 0, got {volatility}")
    if not math.isfinite(rate):
        raise ValueError(f"rate must be finite, got {rate}")
    if not math.isfinite(dividend_yield):
        raise ValueError(f"dividend_yield must be finite, got {dividend_yield}")


def bsm_price_and_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
) -> BSMResult:
    """Compute exact BSM price and analytical Greeks for a European call or put."""
    _validate_bsm_inputs(
        spot, strike, maturity, rate, volatility, dividend_yield, option_type
    )

    if maturity == 0.0:
        intrinsic = max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
        if option_type == "call":
            delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return BSMResult(
            price=intrinsic,
            option_type=option_type,
            greeks=BSMGreeks(delta=delta, gamma=0.0, vega=0.0, theta=0.0, rho=0.0),
            d1=None,
            d2=None,
        )

    sqrt_t = math.sqrt(maturity)
    vol_sqrt_t = volatility * sqrt_t
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility * volatility) * maturity
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    disc_q = math.exp(-dividend_yield * maturity)
    disc_r = math.exp(-rate * maturity)
    pdf_d1 = float(norm.pdf(d1))

    if option_type == "call":
        nd1 = float(norm.cdf(d1))
        nd2 = float(norm.cdf(d2))
        price = spot * disc_q * nd1 - strike * disc_r * nd2
        delta = disc_q * nd1
        theta = (
            -(spot * disc_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
            - rate * strike * disc_r * nd2
            + dividend_yield * spot * disc_q * nd1
        )
        rho = strike * maturity * disc_r * nd2
    else:
        n_neg_d1 = float(norm.cdf(-d1))
        n_neg_d2 = float(norm.cdf(-d2))
        price = strike * disc_r * n_neg_d2 - spot * disc_q * n_neg_d1
        delta = -disc_q * n_neg_d1
        theta = (
            -(spot * disc_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
            + rate * strike * disc_r * n_neg_d2
            - dividend_yield * spot * disc_q * n_neg_d1
        )
        rho = -strike * maturity * disc_r * n_neg_d2

    gamma = (disc_q * pdf_d1) / (spot * vol_sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t

    return BSMResult(
        price=float(price),
        option_type=option_type,
        greeks=BSMGreeks(
            delta=float(delta),
            gamma=float(gamma),
            vega=float(vega),
            theta=float(theta),
            rho=float(rho),
        ),
        d1=float(d1),
        d2=float(d2),
    )


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    vol_lower: float = 1e-6,
    vol_upper: float = 5.0,
) -> float:
    """Invert BSM price for implied volatility using Brent's root-finding method."""
    if maturity <= 0.0:
        raise ValueError("maturity must be strictly > 0 to solve for implied volatility.")
    if not (math.isfinite(market_price) and market_price > 0.0):
        raise ValueError(f"market_price must be finite and > 0, got {market_price}")

    disc_q = math.exp(-dividend_yield * maturity)
    disc_r = math.exp(-rate * maturity)
    if option_type == "call":
        lower_bound = max(spot * disc_q - strike * disc_r, 0.0)
        upper_bound = spot * disc_q
    else:
        lower_bound = max(strike * disc_r - spot * disc_q, 0.0)
        upper_bound = strike * disc_r

    if not (lower_bound < market_price < upper_bound):
        raise ValueError(
            f"market_price={market_price} violates no-arbitrage bounds "
            f"({lower_bound:.6f}, {upper_bound:.6f})."
        )

    def objective(vol: float) -> float:
        return (
            bsm_price_and_greeks(
                spot=spot,
                strike=strike,
                maturity=maturity,
                rate=rate,
                volatility=vol,
                option_type=option_type,
                dividend_yield=dividend_yield,
            ).price
            - market_price
        )

    return float(brentq(objective, vol_lower, vol_upper, xtol=1e-10, rtol=1e-10))
