# quant-lab

[![CI](https://github.com/Refu03/quant-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Refu03/quant-lab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

A tested, reproducible Python library for **financial mathematics, derivatives pricing, Monte Carlo simulation, portfolio risk analytics, and time-series econometrics**.

Built with strict mathematical verification (put-call parity, finite-difference Greek validation, CRR-to-BSM convergence, deterministic RNG seeding, and strictly causal volatility estimation with zero look-ahead bias).

> **Educational & Research Disclaimer:** All models, simulations, and analytics in this repository are for mathematical education and quantitative research only. They do **not** constitute financial or investment advice and do not guarantee future returns.

---

## Key Modules & Mathematical Foundations

| Module | Capabilities | Numerical Verification |
| :--- | :--- | :--- |
| [`black_scholes.py`](src/quant_lab/black_scholes.py) | Analytical European Call/Put pricing with continuous dividend yield $q$, full Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$), and Brent implied-volatility solver | Put-call parity ($< 10^{-11}$), central finite-difference $\Delta$ and $\Gamma$, IV inversion accuracy ($< 10^{-8}$) |
| [`binomial.py`](src/quant_lab/binomial.py) | Cox-Ross-Rubinstein (CRR) recombining lattice supporting both **European** and **American** early-exercise options | Monotone convergence to BSM exact price as $N \to \infty$; American put $\ge$ European put early-exercise premium |
| [`heston.py`](src/quant_lab/heston.py) | Heston (1993) stochastic volatility Monte Carlo pricer (Full-Truncation Euler + antithetic variates), Feller diagnostics, and BSM implied-volatility smile extraction | BSM limiting case ($\xi = 0, v_0 = \theta$), equity skew ($\rho < 0$), symmetric smile ($\rho = 0$), and put-call parity |
| [`monte_carlo.py`](src/quant_lab/monte_carlo.py) | Exact log-space GBM path simulator and terminal European pricer with **antithetic variates** and 95% confidence intervals | Exact log-space transition (zero discretization bias); variance reduction & CI coverage against BSM |
| [`pde.py`](src/quant_lab/pde.py) | Rannacher-smoothed Crank-Nicolson finite-difference PDE solver in log-spot space (tridiagonal banded LU for European; Projected SOR free-boundary solver for American) | Second-order $O(\Delta x^2)$ BSM convergence, spatial $\Delta/\Gamma$ accuracy, CRR($N=600$) American put agreement, and dividend early-exercise premium |
| [`portfolio.py`](src/quant_lab/portfolio.py) | Annualized return/volatility, Sharpe & Sortino ratios, maximum drawdown, historical VaR/CVaR, and long-only SLSQP minimum-variance optimization | Deterministic synthetic multi-asset generator; weight normalization ($\sum w_i = 1, w_i \ge 0$) & risk bounds |
| [`garch.py`](src/quant_lab/garch.py) | Stationary $\text{GARCH}(1,1)$ Gaussian QML estimation (SLSQP), strictly causal variance filtering, Kupiec (1995) POF likelihood-ratio test, and out-of-sample parametric VaR backtesting | Synthetic parameter/persistence recovery, zero look-ahead causality check, Kupiec calibrated vs. miscalibrated detection |
| [`timeseries.py`](src/quant_lab/timeseries.py) | Distributional moments, Jarque-Bera normality test, sample ACF, Ljung-Box $Q$ statistic, OLS $\text{AR}(1)$ estimation, and causal RiskMetrics EWMA volatility | Strict causality check (future shocks never alter prior volatility estimates); synthetic $\text{AR}(1)$ recovery |
| [`visualization.py`](src/quant_lab/visualization.py) | Headless Matplotlib (`Agg`) financial charts with explicit parameters, units, and seed attribution | Reproducible PNG generation via `scripts/generate_figures.py` |

---

## Core Equations

### Black-Scholes-Merton (with continuous dividend yield $q$)

$$C(S, K, T, r, q, \sigma) = S e^{-qT}\Phi(d_1) - K e^{-rT}\Phi(d_2)$$

$$d_1 = \frac{\ln(S/K) + \left(r - q + \tfrac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

### Black-Scholes PDE in Log-Spot Space ($x = \ln S,\ \tau = T - t$)

$$\frac{\partial V}{\partial \tau} = \frac{1}{2}\sigma^2 \frac{\partial^2 V}{\partial x^2} + \left(r - q - \tfrac{1}{2}\sigma^2\right)\frac{\partial V}{\partial x} - r V, \qquad V(x, \tau) \ge \text{payoff}(e^x)\ \text{(American PSOR)}$$

### Heston (1993) Stochastic Volatility SDE

$$dS_t = (r - q) S_t\,dt + \sqrt{v_t}\,S_t\,dW_t^S, \qquad dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v, \qquad dW_t^S dW_t^v = \rho\,dt$$

### $\text{GARCH}(1,1)$ Conditional Variance & Kupiec POF Test

$$\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2 \quad (\omega > 0,\ \alpha + \beta < 1), \qquad LR_{\text{POF}} = -2 \ln \frac{(1-p)^{N-x}p^x}{(1-\hat{p})^{N-x}\hat{p}^x} \sim \chi^2_1$$

### Causal RiskMetrics EWMA Conditional Variance

$$\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1 - \lambda) r_{t-1}^2, \qquad \lambda = 0.94$$

---

## Reproducible Visual Diagnostics

Generated directly via `uv run python scripts/generate_figures.py`:

### 1. CRR Binomial Tree Convergence to Black-Scholes-Merton
![CRR Binomial vs BSM Convergence](docs/figures/crr_bsm_convergence.png)

### 2. Black-Scholes-Merton Option Value & Analytical Greeks
![BSM Value and Greeks](docs/figures/bsm_greeks_profile.png)

### 3. Antithetic Monte Carlo Variance Reduction & Causal EWMA Volatility
![Monte Carlo Variance Reduction and EWMA Volatility](docs/figures/mc_and_ewma_volatility.png)

### 4. Heston Stochastic Volatility: Implied Volatility Skew & Smile
![Heston Implied Volatility Smile](docs/figures/heston_iv_smile.png)

### 5. Out-of-Sample GARCH(1,1) Volatility & 95% VaR Kupiec Backtest
![GARCH(1,1) Volatility and Kupiec VaR Backtest](docs/figures/garch_var_backtest.png)

### 6. Crank-Nicolson PDE Convergence & American Put Early-Exercise Premium
![Crank-Nicolson PDE Convergence and American Put](docs/figures/crank_nicolson_pde.png)

---

## Installation & Quickstart

Requires Python `3.11+` and [`uv`](https://docs.astral.sh/uv/) (or standard `pip`):

```bash
git clone https://github.com/Refu03/quant-lab.git
cd quant-lab
uv sync --python 3.11
```

### Example Usage

```python
from quant_lab import (
    bsm_price_and_greeks,
    crr_option_price,
    implied_volatility,
    price_european_mc,
)

# 1. Analytical Black-Scholes-Merton price & Greeks
res = bsm_price_and_greeks(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.20)
print(f"BSM Call: {res.price:.4f} | Delta: {res.greeks.delta:.4f} | Gamma: {res.greeks.gamma:.4f}")

# 2. Recover implied volatility via Brent's method
iv = implied_volatility(res.price, spot=100.0, strike=100.0, maturity=1.0, rate=0.05)
print(f"Recovered IV: {iv:.6%}")

# 3. Cross-check with CRR Binomial (N=400) and Antithetic Monte Carlo (N=100,000)
crr = crr_option_price(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.20, steps=400)
mc = price_european_mc(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.20, n_paths=100_000, seed=42)
print(f"CRR(400): {crr.price:.4f} | MC(100k): {mc.price:.4f} ± {1.96 * mc.standard_error:.4f}")
```

---

## Testing & Verification

```bash
# Static analysis / linting
uv run --python 3.11 ruff check src tests scripts

# Unit & numerical validation suite
uv run --python 3.11 pytest

# Regenerate README figures
uv run --python 3.11 python scripts/generate_figures.py
```

---

## Roadmap

- [x] Heston stochastic volatility Monte Carlo pricer & implied volatility smile visualization (#1)
- [x] GARCH(1,1) maximum likelihood estimation with Kupiec POF VaR backtesting (#2)
- [x] Crank-Nicolson finite-difference PDE solver for European & American options (#3)
- [ ] Yield-curve bootstrapping (zero-coupon & forward rates)

---

## License

MIT License — see [LICENSE](LICENSE).
