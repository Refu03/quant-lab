"""Comprehensive unit and mathematical-invariant tests for quant_lab."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from quant_lab.binomial import crr_option_price
from quant_lab.black_scholes import bsm_price_and_greeks, implied_volatility
from quant_lab.monte_carlo import price_european_mc, simulate_gbm_paths
from quant_lab.portfolio import (
    analyze_portfolio_returns,
    generate_synthetic_asset_returns,
    minimum_variance_weights,
)
from quant_lab.timeseries import (
    diagnose_return_series,
    ewma_volatility,
    fit_ar1_ols,
    generate_synthetic_ar1,
)
from quant_lab.visualization import plot_binomial_convergence


class TestBlackScholesMerton:
    def test_put_call_parity_with_dividends(self) -> None:
        s, k, t, r, q, vol = 105.0, 100.0, 0.75, 0.045, 0.015, 0.24
        call = bsm_price_and_greeks(s, k, t, r, vol, option_type="call", dividend_yield=q)
        put = bsm_price_and_greeks(s, k, t, r, vol, option_type="put", dividend_yield=q)
        rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
        assert math.isclose(call.price - put.price, rhs, rel_tol=1e-12, abs_tol=1e-12)

    def test_greeks_match_central_finite_differences(self) -> None:
        s, k, t, r, q, vol = 100.0, 100.0, 1.0, 0.05, 0.01, 0.20
        res = bsm_price_and_greeks(s, k, t, r, vol, option_type="call", dividend_yield=q)

        eps_s = 1e-4
        up_s = bsm_price_and_greeks(s + eps_s, k, t, r, vol, "call", q).price
        dn_s = bsm_price_and_greeks(s - eps_s, k, t, r, vol, "call", q).price
        fd_delta = (up_s - dn_s) / (2.0 * eps_s)

        # Optimal step size for second derivative in IEEE-754 float64 (~S * eps_mach^(1/4))
        eps_g = 1e-2
        up_g = bsm_price_and_greeks(s + eps_g, k, t, r, vol, "call", q).price
        dn_g = bsm_price_and_greeks(s - eps_g, k, t, r, vol, "call", q).price
        fd_gamma = (up_g - 2.0 * res.price + dn_g) / (eps_g**2)

        eps_v = 1e-5
        fd_vega = (
            bsm_price_and_greeks(s, k, t, r, vol + eps_v, "call", q).price
            - bsm_price_and_greeks(s, k, t, r, vol - eps_v, "call", q).price
        ) / (2.0 * eps_v)

        eps_r = 1e-5
        fd_rho = (
            bsm_price_and_greeks(s, k, t, r + eps_r, vol, "call", q).price
            - bsm_price_and_greeks(s, k, t, r - eps_r, vol, "call", q).price
        ) / (2.0 * eps_r)

        eps_t = 1e-5
        # Theta = dV/dt = -dV/dT
        fd_theta = -(
            bsm_price_and_greeks(s, k, t + eps_t, r, vol, "call", q).price
            - bsm_price_and_greeks(s, k, t - eps_t, r, vol, "call", q).price
        ) / (2.0 * eps_t)

        assert math.isclose(res.greeks.delta, fd_delta, rel_tol=1e-6)
        assert math.isclose(res.greeks.gamma, fd_gamma, rel_tol=1e-4)
        assert math.isclose(res.greeks.vega, fd_vega, rel_tol=1e-6)
        assert math.isclose(res.greeks.rho, fd_rho, rel_tol=1e-6)
        assert math.isclose(res.greeks.theta, fd_theta, rel_tol=1e-5)

    def test_maturity_zero_boundary_and_implied_vol_roundtrip(self) -> None:
        exp_call = bsm_price_and_greeks(110.0, 100.0, 0.0, 0.05, 0.2, "call")
        assert exp_call.price == pytest.approx(10.0)
        assert exp_call.greeks.delta == pytest.approx(1.0)

        target_vol = 0.275
        price = bsm_price_and_greeks(100.0, 95.0, 0.5, 0.03, target_vol, "put").price
        recovered = implied_volatility(price, 100.0, 95.0, 0.5, 0.03, "put")
        assert recovered == pytest.approx(target_vol, abs=1e-8)

        with pytest.raises(ValueError):
            implied_volatility(0.01, 100.0, 150.0, 0.5, 0.03, "put")


class TestBinomialAndMonteCarlo:
    def test_crr_converges_to_bsm_and_american_put_exceeds_european(self) -> None:
        s, k, t, r, vol = 100.0, 100.0, 1.0, 0.05, 0.20
        bsm_call = bsm_price_and_greeks(s, k, t, r, vol, "call").price
        crr_call = crr_option_price(s, k, t, r, vol, steps=400, option_type="call").price
        assert abs(crr_call - bsm_call) < 0.02

        eu_put = crr_option_price(
            s, k, t, r, vol, steps=200, option_type="put", exercise_style="european"
        ).price
        am_put = crr_option_price(
            s, k, t, r, vol, steps=200, option_type="put", exercise_style="american"
        ).price
        assert am_put > eu_put

    def test_monte_carlo_reproducible_and_close_to_bsm(self) -> None:
        s, k, t, r, vol = 100.0, 100.0, 1.0, 0.05, 0.20
        bsm_call = bsm_price_and_greeks(s, k, t, r, vol, "call").price

        mc1 = price_european_mc(s, k, t, r, vol, n_paths=40_000, antithetic=True, seed=42)
        mc2 = price_european_mc(s, k, t, r, vol, n_paths=40_000, antithetic=True, seed=42)
        assert mc1.price == mc2.price
        assert abs(mc1.price - bsm_call) < 3.5 * mc1.standard_error

        paths = simulate_gbm_paths(100.0, 0.05, 0.2, 1.0, n_steps=12, n_paths=50, seed=99)
        assert paths.shape == (50, 13)
        assert np.allclose(paths[:, 0], 100.0)


class TestPortfolioAndTimeSeries:
    def test_portfolio_metrics_and_min_variance_weights(self) -> None:
        df = generate_synthetic_asset_returns(n_days=504, n_assets=4, seed=123)
        cov = df.cov().to_numpy()
        w_min = minimum_variance_weights(cov, long_only=True)
        w_eq = np.full(4, 0.25)

        assert np.isclose(np.sum(w_min), 1.0, atol=1e-9)
        assert np.all(w_min >= -1e-9)
        assert float(w_min @ cov @ w_min) <= float(w_eq @ cov @ w_eq) + 1e-12

        port_rets = df.to_numpy() @ w_min
        metrics = analyze_portfolio_returns(port_rets, risk_free_rate_annual=0.02)
        assert metrics.observations == 504
        assert metrics.annualized_volatility > 0.0
        assert metrics.historical_cvar_95 >= metrics.historical_var_95
        assert 0.0 <= metrics.max_drawdown <= 1.0

    def test_ar1_estimation_and_diagnostics(self) -> None:
        true_phi = 0.55
        series = generate_synthetic_ar1(n_obs=1500, alpha=0.001, phi=true_phi, sigma=0.01, seed=7)
        est = fit_ar1_ols(series)
        assert abs(est.phi - true_phi) < 4.0 * est.phi_se
        assert est.r_squared > 0.15

        diag = diagnose_return_series(series, max_lag=5)
        assert diag.acf_lags[0] > 0.4
        assert diag.ljung_box_pvalue < 0.01

        ewma = ewma_volatility(series, decay=0.94)
        assert ewma.shape == series.shape
        assert np.all(np.isfinite(ewma))
        assert np.all(ewma >= 0.0)


def test_visualization_headless_png(tmp_path: Path) -> None:
    out_file = tmp_path / "crr_convergence.png"
    saved = plot_binomial_convergence(out_file)
    assert saved.exists()
    assert saved.stat().st_size > 1000
