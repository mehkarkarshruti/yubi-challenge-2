# Illiquid Asset Valuation & Conformal Uncertainty Calibration

> **Single-Command Run**: `make run` (builds and runs the Dockerized benchmark pipeline; use `make test` to run all 32 `pytest` invariants inside the container).

Deterministic fixed-income valuation engine and distribution-free conformal uncertainty calibration for illiquid corporate bonds. Combines analytical yield-curve discounting with `HistGradientBoostingRegressor` residual and quantile models, calibrated via Split Conformal Prediction (SCP), Conformalized Quantile Regression (CQR), and liquidity-tier Mondrian Conformal Calibration.

## Repository Layout

```text
.
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.lock
├── README.md
├── SUBMISSION.md
├── src/
│   ├── __init__.py
│   ├── fixed_income_math.py      # YieldCurve, BondSpec, PV, YTM/Z-spread solvers, duration, DV01, convexity
│   ├── synthetic_market.py       # Seeded illiquid bond generator, heteroscedastic staleness noise, stressed slice
│   ├── valuation_model.py        # Vectorized analytical baseline + HistGBT residual & quantile estimators
│   ├── conformal_calibrator.py   # SCP, CQR, and liquidity-tier Mondrian conformal calibrators
│   ├── benchmarks.py             # Point accuracy, coverage, Winkler score, and latency benchmarking
│   └── main.py                   # Single-command CLI entrypoint
└── tests/
    ├── test_math_invariants.py         # Price-yield parity, monotonicity, par pricing, DV01 FD checks
    └── test_calibration_invariants.py  # Coverage guarantees, width monotonicity, Mondrian, NaN/Inf, seed determinism
```

## Mathematical & Calibration Guarantees

- **Fixed-Income Invariants**: Price–YTM and Z-spread round-trip parity within `1e-6`, strict price-vs-yield monotonicity, par-bond pricing (`coupon == ytm`), positive durations/convexity, and analytical DV01 matching central finite differences.
- **Distribution-Free Coverage**: Finite-sample conformal quantile adjustment $\lceil (n+1)(1-\alpha) \rceil / n$ ensures marginal coverage $\ge 1 - \alpha$ under exchangeability (SCP, CQR) and conditional subgroup coverage across `liquid`, `semi_liquid`, and `illiquid` tiers (Mondrian).
- **Numerical Stability**: Input sanitization, clipping, and non-crossing quantile enforcement guarantee zero `NaN`/`Inf` outputs even under extreme illiquidity or corrupted trade marks.

## Quickstart

### Run the End-to-End Benchmark CLI
```bash
python -m src.main
```
Runs deterministic training (`n=1800`), calibration (`n=600`), nominal testing (`n=600`), and stressed-regime evaluation (`n=500`) in ~8.6 seconds (Docker-verified), printing summary tables for 90% ($\alpha=0.10$) and 95% ($\alpha=0.05$) confidence levels.

To evaluate an out-of-sample bond CSV dataset (automatically masking `observed_price` input features when `true_price` is absent to prevent target leakage):
```bash
python -m src.main --input path/to/data.csv
```

### Run the Automated Test Suite
```bash
python -m pytest -v
```
Executes all 32 invariant tests across fixed-income math and conformal calibration (including multi-seed 12-seed coverage checks, small-sample `np.inf` conformal bounds, CSV leakage masking, and edge cases).

### Run via Docker
```bash
docker build -t yubi-challenge-2 .
docker run --rm yubi-challenge-2
```
