# GitHub Copilot Instructions — `quant-lab`

This repository is a tested Python 3.11+ financial mathematics, derivatives pricing, and econometrics library.

## Mandatory Engineering Standards
1. **Type Safety & Style:** Use `from __future__ import annotations`, complete Python type hints, frozen `@dataclass(frozen=True)` result containers, and pass `uv run --python 3.11 ruff check src tests scripts` (100-char max line length).
2. **Mathematical Rigor & Independent Verification:** Every new pricing or econometric model MUST document its exact SDE/PDE/formula, assumptions, and limitations in the module docstring, and include independent mathematical invariant tests in `tests/` (e.g., put-call parity, BSM limiting cases, finite-difference Greeks, or grid convergence).
3. **Zero Look-Ahead Bias:** Any time-series filter, volatility estimator, or backtest MUST be strictly causal (`t` depends only on `0..t-1`) and verified with an explicit future-mutation causality test.
4. **Deterministic Reproducibility:** All stochastic simulations and synthetic data generators MUST accept an explicit `seed: int` parameter using `np.random.default_rng(seed)`.
5. **Educational Disclaimer:** Never present quantitative models or backtests as investment advice or guaranteed financial returns.

## Verification Commands
```bash
uv run --python 3.11 ruff check src tests scripts
uv run --python 3.11 pytest -v
uv run --python 3.11 python scripts/generate_figures.py
```
