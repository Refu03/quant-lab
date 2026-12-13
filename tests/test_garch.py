"""Unit and mathematical-invariant tests for GARCH(1,1) MLE & Kupiec POF VaR backtesting."""

from __future__ import annotations

import numpy as np
import pytest

from quant_lab.garch import (
    backtest_garch_var,
    filter_garch11_variance,
    fit_garch11_mle,
    kupiec_pof_test,
    simulate_garch11,
)


def test_garch11_mle_recovers_synthetic_persistence_and_vol() -> None:
    omega_true, alpha_true, beta_true = 2e-6, 0.09, 0.88
    returns, _ = simulate_garch11(
        n_obs=2500, omega=omega_true, alpha=alpha_true, beta=beta_true, seed=42
    )
    fit = fit_garch11_mle(returns, periods_per_year=252)

    assert fit.converged is True
    assert fit.omega > 0.0
    assert 0.0 < fit.alpha < 0.3
    assert 0.6 < fit.beta < 0.99
    assert fit.persistence < 1.0
    assert abs(fit.persistence - (alpha_true + beta_true)) < 0.05

    true_uncond_vol = np.sqrt((omega_true / (1.0 - alpha_true - beta_true)) * 252.0)
    assert abs(fit.unconditional_vol_annualized - true_uncond_vol) / true_uncond_vol < 0.15


def test_garch11_variance_filter_is_strictly_causal() -> None:
    returns, _ = simulate_garch11(n_obs=400, seed=11)
    cutoff = 200
    mutated = returns.copy()
    mutated[cutoff:] *= 8.0

    var_orig = filter_garch11_variance(returns, omega=1e-6, alpha=0.08, beta=0.90)
    var_mut = filter_garch11_variance(mutated, omega=1e-6, alpha=0.08, beta=0.90)

    # Variance at index `cutoff` depends only on returns[0..cutoff-1] -> strictly identical
    np.testing.assert_allclose(var_orig[: cutoff + 1], var_mut[: cutoff + 1], rtol=0.0, atol=0.0)


def test_kupiec_pof_accepts_calibrated_and_rejects_miscalibrated() -> None:
    # Well-calibrated 95% VaR: 50 breaches in 1000 days (exact 5%)
    good = np.zeros(1000, dtype=bool)
    good[:50] = True
    res_good = kupiec_pof_test(good, confidence_level=0.95)
    assert res_good.n_exceedances == 50
    assert res_good.lr_stat < 1e-10
    assert res_good.p_value > 0.99
    assert res_good.reject_at_5pct is False

    # Severely under-estimated risk: 110 breaches in 1000 days (11% vs 5% nominal)
    bad = np.zeros(1000, dtype=bool)
    bad[:110] = True
    res_bad = kupiec_pof_test(bad, confidence_level=0.95)
    assert res_bad.p_value < 0.001
    assert res_bad.reject_at_5pct is True

    # Edge case: 0 breaches
    none_exc = np.zeros(100, dtype=bool)
    res_zero = kupiec_pof_test(none_exc, confidence_level=0.95)
    assert res_zero.lr_stat > 0.0
    assert res_zero.p_value < 0.05


def test_out_of_sample_garch_var_backtest_passes_kupiec_on_gaussian_garch() -> None:
    returns, _ = simulate_garch11(n_obs=2000, omega=1.5e-6, alpha=0.08, beta=0.90, seed=7)
    bt = backtest_garch_var(returns, confidence_level=0.95, train_fraction=0.5)

    assert bt.var_series.size == 1000
    assert np.all(bt.var_series > 0.0)
    assert bt.kupiec.n_obs == 1000
    assert bt.kupiec.reject_at_5pct is False
    assert 0.03 <= bt.kupiec.observed_rate <= 0.07


def test_garch_and_kupiec_input_validation() -> None:
    with pytest.raises(ValueError, match="alpha"):
        simulate_garch11(n_obs=100, omega=1e-6, alpha=0.5, beta=0.6)
    with pytest.raises(ValueError, match="confidence_level"):
        kupiec_pof_test(np.zeros(50, dtype=bool), confidence_level=0.4)
    with pytest.raises(ValueError, match="30"):
        fit_garch11_mle(np.zeros(10))
