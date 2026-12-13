"""Cox-Ross-Rubinstein (CRR) binomial option pricing tree for European and American options.

Mathematical Formulation
------------------------
For ``steps`` equal intervals of length ``dt = T / steps``:

    u = exp(sigma * sqrt(dt))
    d = 1 / u
    p = (exp((r - q) * dt) - d) / (u - d)

Arbitrage-free discretization requires ``0 < p < 1``. Backward induction discounts expected
continuation values at ``exp(-r * dt)`` and compares against immediate exercise payoff for
American options.

Assumptions & Limitations
-------------------------
- Recombining constant-volatility lattice; exhibits even/odd step oscillation around strike.
- Converges at O(1/N) to Black-Scholes-Merton for European options as ``steps -> infinity``.
- Educational/research model only; not investment advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

OptionType = Literal["call", "put"]
ExerciseStyle = Literal["european", "american"]


@dataclass(frozen=True)
class BinomialResult:
    """Output of a CRR binomial lattice valuation."""

    price: float
    option_type: OptionType
    exercise_style: ExerciseStyle
    steps: int
    up_factor: float
    down_factor: float
    risk_neutral_prob: float


def crr_option_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    steps: int = 200,
    option_type: OptionType = "call",
    exercise_style: ExerciseStyle = "european",
    dividend_yield: float = 0.0,
) -> BinomialResult:
    """Price a European or American option using a vectorized CRR recombining binomial tree."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if exercise_style not in ("european", "american"):
        raise ValueError(
            f"exercise_style must be 'european' or 'american', got {exercise_style!r}"
        )
    if spot <= 0.0 or strike <= 0.0 or volatility <= 0.0 or maturity <= 0.0:
        raise ValueError("spot, strike, maturity, and volatility must all be > 0.")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    dt = maturity / steps
    u = math.exp(volatility * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((rate - dividend_yield) * dt)
    p = (growth - d) / (u - d)
    if not (0.0 < p < 1.0):
        raise ValueError(
            f"Invalid risk-neutral probability p={p:.6f}; increase steps so 0 < p < 1."
        )

    disc = math.exp(-rate * dt)
    j = np.arange(steps + 1, dtype=np.float64)
    terminal_spots = spot * (u**j) * (d ** (steps - j))

    if option_type == "call":
        values = np.maximum(terminal_spots - strike, 0.0)
    else:
        values = np.maximum(strike - terminal_spots, 0.0)

    for step in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if exercise_style == "american":
            k = np.arange(step + 1, dtype=np.float64)
            node_spots = spot * (u**k) * (d ** (step - k))
            intrinsic = (
                np.maximum(node_spots - strike, 0.0)
                if option_type == "call"
                else np.maximum(strike - node_spots, 0.0)
            )
            values = np.maximum(values, intrinsic)

    return BinomialResult(
        price=float(values[0]),
        option_type=option_type,
        exercise_style=exercise_style,
        steps=steps,
        up_factor=float(u),
        down_factor=float(d),
        risk_neutral_prob=float(p),
    )
