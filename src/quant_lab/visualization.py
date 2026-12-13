"""Reproducible headless financial visualization utilities using Matplotlib (Agg backend).

Ensures charts run reliably on Windows CLI without interactive GUI windows, with explicit
units, non-misleading axes, and source/seed attribution.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .binomial import crr_option_price
from .black_scholes import bsm_price_and_greeks


def plot_binomial_convergence(
    output_path: str | Path,
    spot: float = 100.0,
    strike: float = 100.0,
    maturity: float = 1.0,
    rate: float = 0.05,
    volatility: float = 0.20,
    step_counts: tuple[int, ...] = (10, 25, 50, 100, 200, 400),
) -> Path:
    """Save a publication-style CRR binomial convergence plot against closed-form BSM."""
    bsm_price = bsm_price_and_greeks(
        spot=spot,
        strike=strike,
        maturity=maturity,
        rate=rate,
        volatility=volatility,
        option_type="call",
    ).price

    crr_prices = np.array(
        [
            crr_option_price(
                spot=spot,
                strike=strike,
                maturity=maturity,
                rate=rate,
                volatility=volatility,
                steps=n,
                option_type="call",
                exercise_style="european",
            ).price
            for n in step_counts
        ],
        dtype=np.float64,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    ax.plot(step_counts, crr_prices, marker="o", linewidth=1.8, label="CRR Binomial Price")
    ax.axhline(bsm_price, linestyle="--", linewidth=1.4, label=f"BSM Exact ({bsm_price:.4f})")
    ax.set_title("European Call Price Convergence: CRR Binomial vs. Black-Scholes-Merton")
    ax.set_xlabel("Number of Binomial Time Steps (N)")
    ax.set_ylabel("Option Price (currency units)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.text(
        0.01,
        0.01,
        f"Parameters: S={spot}, K={strike}, T={maturity}y, r={rate:.2%}, sigma={volatility:.2%}. "
        "Educational model only — not investment advice.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out
