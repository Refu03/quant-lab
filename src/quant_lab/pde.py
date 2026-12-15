"""Crank-Nicolson finite-difference PDE solver for European and American options.

Mathematical Formulation
------------------------
In log-spot coordinates x = ln(S) and time-to-maturity tau = T - t, the Black-Scholes PDE is:

    dV/dtau = 0.5 * sigma^2 * d^2V/dx^2 + (r - q - 0.5 * sigma^2) * dV/dx - r * V

Numerical Scheme
----------------
- Uses second-order central differences on a uniform log-spot grid with Rannacher startup
  (2 implicit Euler half-steps at tau = 0 to damp payoff-kink oscillations at S = K),
  followed by Crank-Nicolson (theta = 0.5) time stepping.
- European options are solved in O(M) per step via SciPy banded tridiagonal LU
  (``scipy.linalg.solve_banded``).
- American options enforce the early-exercise free-boundary constraint V(x, tau) >= payoff(e^x)
  via Projected Successive Over-Relaxation (PSOR) at every time step.

Assumptions & Limitations
-------------------------
- Constant r, q, sigma; truncated log-spot domain with asymptotic Dirichlet boundary conditions.
- Educational/research numerical PDE implementation only — not financial or investment advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import solve_banded

OptionType = Literal["call", "put"]
ExerciseStyle = Literal["european", "american"]


@dataclass(frozen=True)
class PDEResult:
    """Finite-difference PDE option valuation and spatial Greek estimates."""

    price: float
    delta: float
    gamma: float
    option_type: OptionType
    exercise_style: ExerciseStyle
    n_space: int
    n_time: int
    spot_grid: np.ndarray
    value_grid: np.ndarray


def _payoff(spots: np.ndarray, strike: float, option_type: OptionType) -> np.ndarray:
    if option_type == "call":
        return np.maximum(spots - strike, 0.0)
    return np.maximum(strike - spots, 0.0)


def _boundary_values(
    s_min: float,
    s_max: float,
    strike: float,
    tau: float,
    rate: float,
    dividend_yield: float,
    option_type: OptionType,
    exercise_style: ExerciseStyle,
) -> tuple[float, float]:
    disc_r = math.exp(-rate * tau)
    disc_q = math.exp(-dividend_yield * tau)
    if option_type == "call":
        v_low = 0.0
        euro_high = max(s_max * disc_q - strike * disc_r, 0.0)
        v_high = max(euro_high, s_max - strike) if exercise_style == "american" else euro_high
        return v_low, v_high
    euro_low = max(strike * disc_r - s_min * disc_q, 0.0)
    v_low = max(euro_low, strike - s_min) if exercise_style == "american" else euro_low
    v_high = 0.0
    return v_low, v_high


def _solve_psor(
    lower: float,
    diag: float,
    upper: float,
    rhs: np.ndarray,
    payoff_inner: np.ndarray,
    init_guess: np.ndarray,
    omega: float = 1.25,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> np.ndarray:
    """Solve tridiagonal LCP (A*x >= rhs, x >= payoff) via Projected SOR."""
    x = np.maximum(init_guess.copy(), payoff_inner)
    m = x.size
    inv_diag = 1.0 / diag

    for _ in range(max_iter):
        max_diff = 0.0
        for j in range(m):
            left = lower * x[j - 1] if j > 0 else 0.0
            right = upper * x[j + 1] if j < m - 1 else 0.0
            gs = (rhs[j] - left - right) * inv_diag
            updated = x[j] + omega * (gs - x[j])
            if updated < payoff_inner[j]:
                updated = payoff_inner[j]
            diff = abs(updated - x[j])
            if diff > max_diff:
                max_diff = diff
            x[j] = updated
        if max_diff < tol:
            break
    return x


def price_option_crank_nicolson(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
    exercise_style: ExerciseStyle = "european",
    dividend_yield: float = 0.0,
    n_space: int = 200,
    n_time: int = 200,
    n_std: float = 5.5,
) -> PDEResult:
    """Price European or American options via Rannacher-smoothed Crank-Nicolson PDE solver."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if exercise_style not in ("european", "american"):
        raise ValueError(f"exercise_style must be 'european' or 'american', got {exercise_style!r}")
    if spot <= 0.0 or strike <= 0.0 or maturity <= 0.0 or volatility <= 0.0:
        raise ValueError("spot, strike, maturity, and volatility must be > 0.")
    if n_space < 20 or n_time < 10:
        raise ValueError("n_space must be >= 20 and n_time >= 10.")

    x_spot = math.log(spot)
    x_center = math.log(strike)
    half_width = max(n_std * volatility * math.sqrt(maturity), abs(x_spot - x_center) + 1.5)
    x_min = x_center - half_width
    x_max = x_center + half_width

    x_grid = np.linspace(x_min, x_max, n_space + 1, dtype=np.float64)
    dx = float(x_grid[1] - x_grid[0])
    s_grid = np.exp(x_grid)
    s_min, s_max = float(s_grid[0]), float(s_grid[-1])

    payoff_all = _payoff(s_grid, strike, option_type)
    payoff_inner = payoff_all[1:-1]
    v = payoff_all.copy()

    mu = rate - dividend_yield - 0.5 * volatility * volatility
    a = 0.5 * (volatility * volatility) / (dx * dx) - 0.5 * mu / dx
    b = -(volatility * volatility) / (dx * dx) - rate
    c = 0.5 * (volatility * volatility) / (dx * dx) + 0.5 * mu / dx

    dt = maturity / n_time
    m_inner = n_space - 1

    # Rannacher startup: 2 implicit Euler half-steps (theta=1.0, dt/2), then (n_time - 1) CN steps
    schedule: list[tuple[float, float]] = [(0.5 * dt, 1.0), (0.5 * dt, 1.0)] + [
        (dt, 0.5) for _ in range(n_time - 1)
    ]

    tau = 0.0
    for step_dt, theta in schedule:
        tau_next = tau + step_dt
        v_low_n, v_high_n = _boundary_values(
            s_min, s_max, strike, tau, rate, dividend_yield, option_type, exercise_style
        )
        v_low_np1, v_high_np1 = _boundary_values(
            s_min, s_max, strike, tau_next, rate, dividend_yield, option_type, exercise_style
        )

        # Left-hand side matrix A = I - theta * dt * L
        a_lower = -theta * step_dt * a
        a_diag = 1.0 - theta * step_dt * b
        a_upper = -theta * step_dt * c

        # Right-hand side matrix B = I + (1 - theta) * dt * L
        b_lower = (1.0 - theta) * step_dt * a
        b_diag = 1.0 + (1.0 - theta) * step_dt * b
        b_upper = (1.0 - theta) * step_dt * c

        inner = v[1:-1]
        rhs = b_diag * inner
        rhs[1:] += b_lower * inner[:-1]
        rhs[:-1] += b_upper * inner[1:]
        rhs[0] += b_lower * v_low_n - a_lower * v_low_np1
        rhs[-1] += b_upper * v_high_n - a_upper * v_high_np1

        if exercise_style == "european":
            ab = np.zeros((3, m_inner), dtype=np.float64)
            ab[0, 1:] = a_upper
            ab[1, :] = a_diag
            ab[2, :-1] = a_lower
            v_next_inner = solve_banded((1, 1), ab, rhs)
        else:
            v_next_inner = _solve_psor(
                lower=a_lower,
                diag=a_diag,
                upper=a_upper,
                rhs=rhs,
                payoff_inner=payoff_inner,
                init_guess=inner,
            )

        v[0] = v_low_np1
        v[1:-1] = v_next_inner
        v[-1] = v_high_np1
        tau = tau_next

    # Interpolate price and local Greeks in log-spot space around x_spot
    price = float(np.interp(x_spot, x_grid, v))
    idx = int(np.clip(np.searchsorted(x_grid, x_spot), 1, n_space - 1))
    dv_dx = float((v[idx + 1] - v[idx - 1]) / (2.0 * dx))
    d2v_dx2 = float((v[idx + 1] - 2.0 * v[idx] + v[idx - 1]) / (dx * dx))
    s_idx = float(s_grid[idx])
    delta = dv_dx / s_idx
    gamma = (d2v_dx2 - dv_dx) / (s_idx * s_idx)

    return PDEResult(
        price=price,
        delta=delta,
        gamma=gamma,
        option_type=option_type,
        exercise_style=exercise_style,
        n_space=n_space,
        n_time=n_time,
        spot_grid=s_grid,
        value_grid=v,
    )
