"""Unit and convergence tests for the Crank-Nicolson finite-difference PDE solver."""

from __future__ import annotations

import math

import pytest

from quant_lab.binomial import crr_option_price
from quant_lab.black_scholes import bsm_price_and_greeks
from quant_lab.pde import price_option_crank_nicolson


def test_crank_nicolson_european_matches_bsm_and_greeks() -> None:
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.05, 0.20
    bsm_call = bsm_price_and_greeks(spot, strike, maturity, rate, vol, "call")
    bsm_put = bsm_price_and_greeks(spot, strike, maturity, rate, vol, "put")

    pde_call = price_option_crank_nicolson(
        spot, strike, maturity, rate, vol, "call", "european", n_space=240, n_time=200
    )
    pde_put = price_option_crank_nicolson(
        spot, strike, maturity, rate, vol, "put", "european", n_space=240, n_time=200
    )

    assert abs(pde_call.price - bsm_call.price) < 0.015
    assert abs(pde_put.price - bsm_put.price) < 0.015
    assert abs(pde_call.delta - bsm_call.greeks.delta) < 0.01
    assert abs(pde_call.gamma - bsm_call.greeks.gamma) < 0.002

    # Put-call parity check
    lhs = pde_call.price - pde_put.price
    rhs = spot - strike * math.exp(-rate * maturity)
    assert abs(lhs - rhs) < 0.015


def test_crank_nicolson_second_order_grid_convergence() -> None:
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.05, 0.20
    exact = bsm_price_and_greeks(spot, strike, maturity, rate, vol, "call").price

    err_coarse = abs(
        price_option_crank_nicolson(
            spot, strike, maturity, rate, vol, "call", "european", n_space=60, n_time=60
        ).price
        - exact
    )
    err_fine = abs(
        price_option_crank_nicolson(
            spot, strike, maturity, rate, vol, "call", "european", n_space=240, n_time=240
        ).price
        - exact
    )
    assert err_fine < err_coarse / 5.0


def test_american_put_matches_crr_and_beats_european() -> None:
    spot, strike, maturity, rate, vol = 100.0, 105.0, 1.0, 0.06, 0.25
    euro_put = bsm_price_and_greeks(spot, strike, maturity, rate, vol, "put").price
    crr_am = crr_option_price(
        spot, strike, maturity, rate, vol, steps=600, option_type="put", exercise_style="american"
    ).price
    pde_am = price_option_crank_nicolson(
        spot, strike, maturity, rate, vol, "put", "american", n_space=200, n_time=160
    ).price

    assert pde_am > euro_put + 0.20
    assert abs(pde_am - crr_am) < 0.03


def test_american_call_dividend_early_exercise_behavior() -> None:
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.05, 0.20
    # Zero dividend: American call equals European call
    am_no_div = price_option_crank_nicolson(
        spot,
        strike,
        maturity,
        rate,
        vol,
        "call",
        "american",
        dividend_yield=0.0,
        n_space=160,
        n_time=140,
    ).price
    eu_no_div = bsm_price_and_greeks(
        spot, strike, maturity, rate, vol, "call", dividend_yield=0.0
    ).price
    assert abs(am_no_div - eu_no_div) < 0.02

    # High dividend yield: American call carries positive early-exercise premium
    am_hi_div = price_option_crank_nicolson(
        spot,
        strike,
        maturity,
        rate,
        vol,
        "call",
        "american",
        dividend_yield=0.09,
        n_space=160,
        n_time=140,
    ).price
    eu_hi_div = bsm_price_and_greeks(
        spot, strike, maturity, rate, vol, "call", dividend_yield=0.09
    ).price
    assert am_hi_div > eu_hi_div + 0.15


def test_pde_input_validation() -> None:
    with pytest.raises(ValueError, match="option_type"):
        price_option_crank_nicolson(100.0, 100.0, 1.0, 0.05, 0.2, option_type="digital")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_space"):
        price_option_crank_nicolson(100.0, 100.0, 1.0, 0.05, 0.2, n_space=5)
