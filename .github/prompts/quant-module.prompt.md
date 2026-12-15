---
mode: agent
description: Scaffold and verify a new quantitative finance or financial mathematics module in quant-lab with full mathematical tests and reproducible figures.
---

Create a new module inside `src/quant_lab/` for the requested financial mathematics or econometric topic:

1. **Module Design (`src/quant_lab/<module>.py`):**
   - Document mathematical formulation, discretization/optimization method, assumptions, units, and limitations in the docstring.
   - Use frozen `@dataclass(frozen=True)` return types and explicit input validation raising `ValueError`.
   - Enforce strict causality (no look-ahead) for time-series models and explicit `seed: int` for stochastic methods.
2. **Public Exports:** Export classes and functions cleanly from `src/quant_lab/__init__.py`.
3. **Mathematical Tests (`tests/test_<module>.py`):**
   - Verify against at least one independent benchmark (closed-form BSM, CRR lattice, put-call parity, synthetic parameter recovery, or future-mutation causality check).
4. **Verification:** Run `uv run --python 3.11 ruff check src tests scripts` and `uv run --python 3.11 pytest -v` and report actual test output.
