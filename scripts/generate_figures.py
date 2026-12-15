"""Generate reproducible publication-style quantitative finance figures for README docs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quant_lab.black_scholes import bsm_price_and_greeks
from quant_lab.garch import backtest_garch_var, filter_garch11_variance, simulate_garch11
from quant_lab.heston import HestonParams, heston_implied_vol_smile
from quant_lab.monte_carlo import price_european_mc
from quant_lab.pde import price_option_crank_nicolson
from quant_lab.timeseries import ewma_volatility
from quant_lab.visualization import plot_binomial_convergence

FIGURES_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"


def generate_bsm_greeks_figure(output_path: Path) -> Path:
    """Plot BSM European call/put prices and analytical Delta, Gamma, and Vega across Spot."""
    spots = np.linspace(60.0, 140.0, 161)
    strike = 100.0
    maturity = 1.0
    rate = 0.05
    vol = 0.20

    calls = [bsm_price_and_greeks(float(s), strike, maturity, rate, vol, "call") for s in spots]
    puts = [bsm_price_and_greeks(float(s), strike, maturity, rate, vol, "put") for s in spots]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=150)

    axes[0, 0].plot(spots, [c.price for c in calls], label="Call Price", linewidth=1.8)
    axes[0, 0].plot(
        spots, [p.price for p in puts], label="Put Price", linewidth=1.8, linestyle="--"
    )
    axes[0, 0].axvline(strike, color="gray", linestyle=":", alpha=0.7)
    axes[0, 0].set_title("Option Value")
    axes[0, 0].set_ylabel("Price (currency units)")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(spots, [c.greeks.delta for c in calls], label="Call Delta", linewidth=1.8)
    axes[0, 1].plot(
        spots, [p.greeks.delta for p in puts], label="Put Delta", linewidth=1.8, linestyle="--"
    )
    axes[0, 1].axvline(strike, color="gray", linestyle=":", alpha=0.7)
    axes[0, 1].set_title("Delta (∂V/∂S)")
    axes[0, 1].set_ylabel("Delta (dimensionless)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(spots, [c.greeks.gamma for c in calls], color="#1f77b4", linewidth=1.8)
    axes[1, 0].axvline(strike, color="gray", linestyle=":", alpha=0.7)
    axes[1, 0].set_title("Gamma (∂²V/∂S²)")
    axes[1, 0].set_xlabel("Spot Price S")
    axes[1, 0].set_ylabel("Gamma")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(spots, [c.greeks.vega for c in calls], color="#2ca02c", linewidth=1.8)
    axes[1, 1].axvline(strike, color="gray", linestyle=":", alpha=0.7)
    axes[1, 1].set_title("Vega (∂V/∂σ)")
    axes[1, 1].set_xlabel("Spot Price S")
    axes[1, 1].set_ylabel("Vega (per +1.00 vol)")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(
        "Black-Scholes-Merton Analytical Value & Greeks Profile", fontsize=12, fontweight="bold"
    )
    fig.text(
        0.01,
        0.01,
        f"Parameters: K={strike}, T={maturity}y, r={rate:.1%}, sigma={vol:.1%}, q=0%. "
        "Educational model only — not investment advice.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def generate_mc_and_ewma_figure(output_path: Path) -> Path:
    """Plot Monte Carlo antithetic vs crude convergence and causal EWMA volatility."""
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.05, 0.20
    exact = bsm_price_and_greeks(spot, strike, maturity, rate, vol, "call").price
    path_counts = [500, 2_000, 5_000, 10_000, 25_000, 50_000, 100_000]

    crude_se = []
    anti_se = []
    for n in path_counts:
        crude_se.append(
            price_european_mc(spot, strike, maturity, rate, vol, n, "call", 0.0, False, 42)
            .standard_error
        )
        anti_se.append(
            price_european_mc(spot, strike, maturity, rate, vol, n, "call", 0.0, True, 42)
            .standard_error
        )

    rng = np.random.default_rng(123)
    quiet = rng.normal(0.0, 0.008, size=180)
    stress = rng.normal(0.0, 0.025, size=90)
    recovery = rng.normal(0.0, 0.010, size=180)
    synthetic_returns = np.concatenate([quiet, stress, recovery])
    ann_vol = ewma_volatility(synthetic_returns, decay=0.94, periods_per_year=252) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    ax1.loglog(path_counts, crude_se, marker="s", linewidth=1.8, label="Standard MC Std. Error")
    ax1.loglog(
        path_counts, anti_se, marker="o", linewidth=1.8, label="Antithetic Variates Std. Error"
    )
    ax1.set_title("Monte Carlo O(1/√N) Variance Reduction")
    ax1.set_xlabel("Number of Simulated Paths (N, log scale)")
    ax1.set_ylabel("Estimator Standard Error (log scale)")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    days = np.arange(synthetic_returns.size)
    ax2.plot(days, ann_vol, linewidth=1.7, color="#d62728", label="Causal EWMA Vol (λ=0.94)")
    ax2.axvspan(180, 270, color="#ff9896", alpha=0.22, label="Synthetic Stress Regime")
    ax2.set_title("Causal RiskMetrics EWMA Annualized Volatility")
    ax2.set_xlabel("Trading Day (t)")
    ax2.set_ylabel("Annualized Volatility (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.text(
        0.01,
        0.01,
        f"Left: European Call (BSM exact={exact:.4f}, seed=42). "
        "Right: Deterministic synthetic regime-switching returns (seed=123). Educational only.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def generate_heston_smile_figure(output_path: Path) -> Path:
    """Plot Heston-implied BSM volatility skew (rho < 0) vs symmetric smile (rho = 0)."""
    spot, maturity, rate = 100.0, 1.0, 0.05
    strikes = np.linspace(75.0, 125.0, 11)

    skew_params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.45, rho=-0.75)
    sym_params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.55, rho=0.0)

    skew_pts = heston_implied_vol_smile(
        spot, strikes, maturity, rate, skew_params, n_paths=50_000, n_steps=100, seed=42
    )
    sym_pts = heston_implied_vol_smile(
        spot, strikes, maturity, rate, sym_params, n_paths=50_000, n_steps=100, seed=42
    )

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=150)
    ax.plot(
        [p.moneyness for p in skew_pts],
        [p.implied_vol * 100.0 for p in skew_pts],
        marker="o",
        linewidth=1.9,
        label="Heston Equity Skew (ρ = -0.75, ξ = 0.45)",
    )
    ax.plot(
        [p.moneyness for p in sym_pts],
        [p.implied_vol * 100.0 for p in sym_pts],
        marker="s",
        linewidth=1.9,
        linestyle="--",
        label="Heston Symmetric Smile (ρ = 0.00, ξ = 0.55)",
    )
    ax.axhline(20.0, color="gray", linestyle=":", linewidth=1.4, label="Flat BSM Baseline (20.0%)")
    ax.set_title("Heston (1993) Stochastic Volatility: Implied Volatility Skew & Smile")
    ax.set_xlabel("Moneyness (K / S)")
    ax.set_ylabel("BSM Implied Volatility (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.text(
        0.01,
        0.01,
        "Full-Truncation Euler MC (50,000 antithetic paths, 100 steps, seed=42; S=100, T=1y, "
        "v0=theta=0.04, kappa=2.0). Educational only.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def generate_garch_var_figure(output_path: Path) -> Path:
    """Plot out-of-sample GARCH(1,1) vs EWMA volatility and 95% VaR exceedances."""
    returns, true_sigma = simulate_garch11(
        n_obs=1200, omega=1.5e-6, alpha=0.08, beta=0.90, seed=7
    )
    bt = backtest_garch_var(returns, confidence_level=0.95, train_fraction=0.5)
    split = 600
    test_ret = returns[split:]
    test_days = np.arange(test_ret.size)

    # Causal GARCH vs EWMA annualized vol on test slice
    init_var = float(np.var(returns[:split] - bt.fit.mean, ddof=1))
    garch_var_full = filter_garch11_variance(
        returns - bt.fit.mean, bt.fit.omega, bt.fit.alpha, bt.fit.beta, init_var
    )
    garch_vol = np.sqrt(garch_var_full[split:] * 252.0) * 100.0
    ewma_vol = ewma_volatility(returns, decay=0.94, periods_per_year=252)[split:] * 100.0
    true_vol = true_sigma[split:] * np.sqrt(252.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.4), dpi=150, sharex=True)

    ax1.plot(test_days, true_vol, color="gray", alpha=0.55, linewidth=1.2, label="True Latent Vol")
    ax1.plot(test_days, garch_vol, color="#1f77b4", linewidth=1.6, label="GARCH(1,1) QML Vol")
    ax1.plot(
        test_days, ewma_vol, color="#ff7f0e", linewidth=1.3, linestyle="--", label="EWMA (λ=0.94)"
    )
    ax1.set_title("Out-of-Sample Conditional Volatility: GARCH(1,1) vs. RiskMetrics EWMA")
    ax1.set_ylabel("Annualized Volatility (%)")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        test_days,
        test_ret * 100.0,
        color="#4a5568",
        linewidth=0.9,
        alpha=0.75,
        label="Daily Return",
    )
    ax2.plot(
        test_days,
        -bt.var_series * 100.0,
        color="#d62728",
        linewidth=1.6,
        label="95% GARCH VaR Bound",
    )
    breach_idx = np.where(bt.exceedances)[0]
    ax2.scatter(
        breach_idx,
        test_ret[breach_idx] * 100.0,
        color="#d62728",
        s=24,
        zorder=5,
        label=f"VaR Breaches ({bt.kupiec.n_exceedances}/{bt.kupiec.n_obs} = "
        f"{bt.kupiec.observed_rate:.1%})",
    )
    ax2.set_title(
        f"Out-of-Sample 95% VaR Backtest — Kupiec POF LR={bt.kupiec.lr_stat:.3f}, "
        f"p={bt.kupiec.p_value:.3f}"
    )
    ax2.set_xlabel("Out-of-Sample Trading Day (t)")
    ax2.set_ylabel("Daily Return / VaR (%)")
    ax2.legend(loc="lower left")
    ax2.grid(True, alpha=0.3)

    fig.text(
        0.01,
        0.01,
        f"Fit on first 600 obs: α={bt.fit.alpha:.3f}, β={bt.fit.beta:.3f}, "
        f"persistence={bt.fit.persistence:.3f} (synthetic GARCH seed=7). Educational only.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def generate_crank_nicolson_figure(output_path: Path) -> Path:
    """Plot Crank-Nicolson O(dx^2) grid convergence and American vs European put premium."""
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.05, 0.20
    exact_call = bsm_price_and_greeks(spot, strike, maturity, rate, vol, "call").price
    grid_sizes = [40, 80, 160, 320]
    errors = [
        abs(
            price_option_crank_nicolson(
                spot, strike, maturity, rate, vol, "call", "european", n_space=n, n_time=n
            ).price
            - exact_call
        )
        for n in grid_sizes
    ]

    am_res = price_option_crank_nicolson(
        spot=100.0,
        strike=105.0,
        maturity=1.0,
        rate=0.06,
        volatility=0.25,
        option_type="put",
        exercise_style="american",
        n_space=200,
        n_time=160,
    )
    eu_res = price_option_crank_nicolson(
        spot=100.0,
        strike=105.0,
        maturity=1.0,
        rate=0.06,
        volatility=0.25,
        option_type="put",
        exercise_style="european",
        n_space=200,
        n_time=160,
    )
    mask = (am_res.spot_grid >= 60.0) & (am_res.spot_grid <= 140.0)
    s_plot = am_res.spot_grid[mask]
    am_vals = am_res.value_grid[mask]
    eu_vals = eu_res.value_grid[mask]
    intrinsic = np.maximum(105.0 - s_plot, 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

    ax1.loglog(grid_sizes, errors, marker="o", linewidth=1.9, label="Crank-Nicolson |Error|")
    ref_line = errors[0] * (grid_sizes[0] / np.array(grid_sizes, dtype=np.float64)) ** 2
    ax1.loglog(grid_sizes, ref_line, linestyle="--", color="gray", label="O(1/N²) Reference")
    ax1.set_title("Crank-Nicolson PDE Convergence vs. BSM")
    ax1.set_xlabel("Grid Resolution (M = N, log scale)")
    ax1.set_ylabel("Absolute Pricing Error (log scale)")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    ax2.plot(s_plot, am_vals, linewidth=2.0, label="American Put (PSOR PDE)")
    ax2.plot(s_plot, eu_vals, linewidth=1.7, linestyle="--", label="European Put (CN PDE)")
    ax2.plot(
        s_plot, intrinsic, linewidth=1.2, linestyle=":", color="gray", label="Intrinsic Payoff"
    )
    ax2.fill_between(
        s_plot, eu_vals, am_vals, alpha=0.18, color="#1f77b4", label="Early-Exercise Premium"
    )
    ax2.set_title("American vs. European Put Valuation (K=105, r=6%, σ=25%)")
    ax2.set_xlabel("Spot Price S")
    ax2.set_ylabel("Option Value (currency units)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.text(
        0.01,
        0.01,
        "Rannacher-smoothed Crank-Nicolson log-spot PDE solver (banded LU + PSOR free boundary). "
        "Educational model only.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p1 = plot_binomial_convergence(FIGURES_DIR / "crr_bsm_convergence.png")
    p2 = generate_bsm_greeks_figure(FIGURES_DIR / "bsm_greeks_profile.png")
    p3 = generate_mc_and_ewma_figure(FIGURES_DIR / "mc_and_ewma_volatility.png")
    p4 = generate_heston_smile_figure(FIGURES_DIR / "heston_iv_smile.png")
    p5 = generate_garch_var_figure(FIGURES_DIR / "garch_var_backtest.png")
    p6 = generate_crank_nicolson_figure(FIGURES_DIR / "crank_nicolson_pde.png")
    for p in (p1, p2, p3, p4, p5, p6):
        print(f"Generated: {p}")


if __name__ == "__main__":
    main()
