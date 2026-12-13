"""Generate reproducible publication-style quantitative finance figures for README docs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quant_lab.black_scholes import bsm_price_and_greeks
from quant_lab.heston import HestonParams, heston_implied_vol_smile
from quant_lab.monte_carlo import price_european_mc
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


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p1 = plot_binomial_convergence(FIGURES_DIR / "crr_bsm_convergence.png")
    p2 = generate_bsm_greeks_figure(FIGURES_DIR / "bsm_greeks_profile.png")
    p3 = generate_mc_and_ewma_figure(FIGURES_DIR / "mc_and_ewma_volatility.png")
    p4 = generate_heston_smile_figure(FIGURES_DIR / "heston_iv_smile.png")
    for p in (p1, p2, p3, p4):
        print(f"Generated: {p}")


if __name__ == "__main__":
    main()
