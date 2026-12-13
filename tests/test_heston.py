"""Unit and mathematical-invariant tests for the Heston stochastic volatility module."""

from __future__ import annotations

import math

import pytest

from quant_lab.black_scholes import bsm_price_and_greeks
from quant_lab.heston import (
    HestonParams,
    heston_implied_vol_smile,
    price_european_heston_mc,
)


def test_heston_reduces_to_bsm_when_vol_of_vol_is_zero() -> None:
    sigma = 0.20
    params = HestonParams(v0=sigma**2, kappa=2.0, theta=sigma**2, xi=0.0, rho=-0.5)
    assert params.feller_satisfied is True
    assert math.isinf(params.feller_ratio)

    bsm = bsm_price_and_greeks(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=sigma)
    heston = price_european_heston_mc(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        params=params,
        option_type="call",
        n_paths=30_000,
        n_steps=60,
        seed=101,
    )
    assert abs(heston.price - bsm.price) < 3.5 * heston.standard_error + 0.05


def test_heston_negative_correlation_produces_equity_skew() -> None:
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.45, rho=-0.75)
    smile = heston_implied_vol_smile(
        spot=100.0,
        strikes=[85.0, 100.0, 115.0],
        maturity=1.0,
        rate=0.05,
        params=params,
        n_paths=30_000,
        n_steps=80,
        seed=42,
    )
    iv_low, iv_atm, iv_high = [pt.implied_vol for pt in smile]
    assert iv_low > iv_atm > iv_high


def test_heston_zero_correlation_produces_symmetric_smile() -> None:
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.55, rho=0.0)
    smile = heston_implied_vol_smile(
        spot=100.0,
        strikes=[85.0, 100.0, 115.0],
        maturity=1.0,
        rate=0.05,
        params=params,
        n_paths=30_000,
        n_steps=80,
        seed=42,
    )
    iv_low, iv_atm, iv_high = [pt.implied_vol for pt in smile]
    assert iv_low > iv_atm
    assert iv_high > iv_atm


def test_heston_put_call_parity_with_common_random_numbers() -> None:
    params = HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.30, rho=-0.6)
    spot, strike, maturity, rate = 100.0, 105.0, 1.0, 0.04
    call = price_european_heston_mc(
        spot, strike, maturity, rate, params, "call", n_paths=20_000, n_steps=60, seed=7
    )
    put = price_european_heston_mc(
        spot, strike, maturity, rate, params, "put", n_paths=20_000, n_steps=60, seed=7
    )
    lhs = call.price - put.price
    rhs = spot - strike * math.exp(-rate * maturity)
    assert abs(lhs - rhs) < 0.25


def test_heston_parameter_validation_and_feller_diagnostics() -> None:
    feller_ok = HestonParams(v0=0.04, kappa=3.0, theta=0.04, xi=0.3, rho=-0.5)
    assert feller_ok.feller_satisfied is True
    assert feller_ok.feller_ratio > 1.0

    feller_violated = HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=0.5, rho=-0.5)
    assert feller_violated.feller_satisfied is False
    assert feller_violated.feller_ratio < 1.0

    with pytest.raises(ValueError, match="rho"):
        HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=1.5)
    with pytest.raises(ValueError, match="v0"):
        HestonParams(v0=-0.01, kappa=2.0, theta=0.04, xi=0.3, rho=0.0)
