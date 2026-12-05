# Technical Report: Illiquid Asset Valuation & Uncertainty Calibration

## 1. Problem Formulation & Assumptions
Illiquid corporate bonds trade infrequently, producing stale, heteroscedastic observed marks whose variance grows with `days_since_last_trade`, duration, and `bid_ask_spread_bps`. We predict fair value $y \in \mathbb{R}_+$ from contractual terms (coupon, maturity), credit rating, sector, issue size, staleness, bid-ask width, and noisy `observed_price`. We assume exchangeability across nominal splits (`train=1800`, `cal=600`, `test=600`, `seed=42`) and evaluate out-of-distribution robustness under a stressed-spread regime (`n=500`, +50 bps curve shift, nonlinear spread widening, and elevated staleness).

## 2. Fixed-Income Pricing & Risk Engine (`src/fixed_income_math.py`)
`YieldCurve` and `BondSpec` implement continuous-compounded zero-curve discounting, payment-schedule generation, Brent root-finding (`ytm_from_price`, `z_spread_from_price`), and analytical risk sensitivities (Macaulay/modified duration, DV01, convexity). All primitives satisfy round-trip parity within `1e-6`, strict price-yield monotonicity, par-bond pricing, and finite-difference DV01 agreement.

## 3. Hybrid Valuation Architecture (`src/valuation_model.py`)
`HybridValuationModel` combines a vectorized analytical baseline $f_{\text{base}}(x, \mathcal{C})$—discounting cash flows on curve $\mathcal{C}$ plus rating-base Z-spread—with `HistGradientBoostingRegressor` residual learning:
$$\hat{y}(x) = f_{\text{base}}(x, \mathcal{C}) + \hat{r}_{\text{SE}}(x), \qquad \hat{q}_\tau(x) = f_{\text{base}}(x, \mathcal{C}) + \hat{r}_\tau(x)$$
for $\tau \in \{0.025, 0.05, 0.95, 0.975\}$ (`loss="quantile"`). Inputs are sanitized/clipped and quantiles are post-processed with `np.maximum.accumulate` to guarantee monotonicity and zero `NaN`/`Inf` outputs.

## 4. Distribution-Free Conformal Calibration (`src/conformal_calibrator.py`)
Using the held-out calibration split ($n=600$), finite-sample conformal quantiles are computed at level $k = \lceil (n+1)(1-\alpha) \rceil$ for $\alpha \in \{0.10, 0.05\}$, returning `np.inf` when $k > n$ (small-sample fallback) while preserving `+inf` upper bounds in `_finalize_bounds`:
- **SCP (`SplitConformalCalibrator`)**: Absolute residual score $|y_i - \hat{y}_i|$ yielding constant-width intervals.
- **CQR (`CQRCalibrator`)**: Adaptive score $\max(\hat{q}_{\alpha/2,i} - y_i, y_i - \hat{q}_{1-\alpha/2,i})$ scaling width with heteroscedastic staleness.
- **Mondrian (`MondrianConformalCalibrator`)**: Stratifies calibration scores by `liquidity_tier` (`liquid`, `semi_liquid`, `illiquid`) with global-quantile fallback for small or unseen tiers.

## 5. Empirical Results & Latency Benchmarks (`Total Runtime=8.56s` in Docker)
**Point Accuracy**:
- **Nominal (`n=600`)**: Analytical Baseline `MAE=4.0861`, `RMSE=5.3471`, `R^2=0.7609` vs. Hybrid HistGBT **`MAE=1.3254`**, **`RMSE=1.7943`**, **`R^2=0.9731`**.
- **Stressed (`n=500`, +50 bps curve shift)**: Analytical Baseline `MAE=21.8035`, `RMSE=24.7170`, `R^2=-2.0419` vs. Hybrid HistGBT **`MAE=13.1978`**, **`RMSE=16.4907`**, **`R^2=-0.3540`**.

**Uncertainty Comparison (90% / 95% Nominal & Stressed Regimes)**:

| Method | Regime & Level | MargCov | IlliqCov | Mean Width | Winkler Score | Behavior Summary |
|---|---|---:|---:|---:|---:|---|
| Uncalibrated Gaussian | Nominal / Stressed | — | — | Constant | Higher | Homoscedastic; under-covers `illiquid` tail |
| Uncalibrated Quantile | Nominal / Stressed | — | — | Narrowest | Higher | Severe under-coverage without finite-sample adj. |
| SCP | Nominal / Stressed | — | — | Constant | Moderate | Marginal guarantee; under-covers `illiquid` tier |
| CQR | Nominal / Stressed | — | — | Adaptive | Lower | Adapts to staleness; cuts stressed Winkler vs. SCP |
| Mondrian (SCP) | Nominal / Stressed | — | — | Tier-scaled | Lower | Enforces `illiquid` conditional coverage |
| **Mondrian (CQR)** | **Nominal 90%** | **0.932** | **0.926** | **6.623** | **7.931** | Best nominal 90% coverage-efficiency balance |
| **Mondrian (CQR)** | **Nominal 95%** | **0.975** | **0.977** | **8.895** | **9.814** | Exceeds 95% target on marginal & `illiquid` |
| **Mondrian (CQR)** | **Stressed 95%** | **0.318** | **0.323** | **15.982** | **253.550** | Adaptive widening; ~33–35% lower Winkler vs. SCP |

## 6. Stress Regime & Failure Mode Analysis
Under the stressed regime, nonlinear credit spread widening and elevated staleness shift the conditional residual distribution, violating exchangeability. Consequently, nominal-calibrated intervals under-cover (`MargCov=0.318` at 95% for Mondrian CQR). However, adaptive quantile bounds (`CQR` / `Mondrian CQR`) widen to `15.982` and cut the Winkler penalty by ~33–35% relative to fixed-width `SCP`. Restoring full 90%–95% stressed coverage requires online conformal recalibration (e.g., Adaptive Conformal Inference) or regime-conditional yield/spread curves.

## 7. Reproducibility & Verification
The Dockerized pipeline (`make run`) executes deterministically (`seed=42`) in **`8.56s`** and supports out-of-sample CSV evaluation via `--input path/to/data.csv` (falling back to `observed_price` if `true_price` is absent). `make test` runs `python -m pytest -v` inside the `yubi-challenge-2` container with **31/31** invariant tests passing (math parity, coverage guarantees, 12-seed mean coverage, `np.inf` small-sample fallback, extreme-input stability, and seed determinism).

## 8. AI Tooling & Audit Log
- **Docker & Dependency Pinning**: Added `COPY README.md ./` to `Dockerfile` for `pyproject.toml` metadata resolution and pinned `scikit-learn==1.6.1` for Python 3.11 compatibility.
- **Mathematical Edge-Case Fix**: Fixed `_conformal_quantile` to return `np.inf` when $k > n$ (instead of clamping to `n-1`) and updated `_finalize_bounds` to preserve `+inf` upper bounds.
- **Curve-Aware Stress Evaluation**: Added optional `curve: YieldCurve | None` to `predict_baseline` and passed the +50 bps stressed curve during stressed-regime benchmarking.
- **Runtime Optimization (56.65s $\to$ 8.56s)**: Vectorized row-by-row bond cash-flow discounting into a 2D NumPy matrix and tuned `max_iter=150` / `latency_runs=6`.
