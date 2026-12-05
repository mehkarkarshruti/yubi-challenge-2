# Technical Report: Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate:** Shruti Gajanan Mehkarkar
- **Institution & Roll No.:** VIT Bhopal University | `23BAI10242`
- **Repository:** `https://github.com/mehkarkarshruti/yubi-challenge-2`
- **Target Commit:** Final HEAD of `main` (submitted to coordinator)

## 1. Problem Formulation & Assumptions
Illiquid corporate bonds trade infrequently, producing stale, heteroscedastic observed marks whose variance grows with `days_since_last_trade`, duration, and `bid_ask_spread_bps`. We predict fair value $y \in \mathbb{R}_+$ from contractual terms, credit rating, sector, issue size, staleness, bid-ask width, and `observed_price`. When `true_price` is unobserved (e.g., out-of-sample CSV mode), we calibrate against noisy subsequent trade marks (`observed_price`) while masking `observed_price` features to prevent target leakage. We assume exchangeability across nominal splits (`train=1800`, `cal=600`, `test=600`, `seed=42`) and stress-test under a +50 bps curve shift and nonlinear spread widening (`n=500`).

## 2. Fixed-Income Pricing & Risk Engine (`src/fixed_income_math.py`)
`YieldCurve` and `BondSpec` implement continuous-compounded zero-curve discounting, payment-schedule generation, Brent root-finding (`ytm_from_price`, `z_spread_from_price`), and analytical risk sensitivities (Macaulay/modified duration, DV01, convexity), satisfying `1e-6` round-trip parity, strict price-yield monotonicity, par pricing, and finite-difference DV01 agreement.

## 3. Hybrid Valuation Architecture (`src/valuation_model.py`) & UI (`N/A, CLI`)
`HybridValuationModel` pairs a vectorized analytical baseline $f_{\text{base}}(x, \mathcal{C})$ with `HistGradientBoostingRegressor` residual learning:
$$\hat{y}(x) = f_{\text{base}}(x, \mathcal{C}) + \hat{r}_{\text{SE}}(x), \qquad \hat{q}_\tau(x) = f_{\text{base}}(x, \mathcal{C}) + \hat{r}_\tau(x)$$
for $\tau \in \{0.025, 0.05, 0.95, 0.975\}$ (`loss="quantile"`). Inputs are sanitized/clipped and quantiles are post-processed via `np.maximum.accumulate` for monotonicity and zero `NaN`/`Inf` outputs. Interface is CLI-only (`N/A, CLI`).

## 4. Distribution-Free Conformal Calibration (`src/conformal_calibrator.py`)
On the held-out calibration split ($n=600$), finite-sample quantiles are computed at $k = \lceil (n+1)(1-\alpha) \rceil$ for $\alpha \in \{0.10, 0.05\}$, returning `np.inf` when $k > n$ and preserving `+inf` upper bounds in `_finalize_bounds`:
- **SCP (`SplitConformalCalibrator`)**: Residual score $|y_i - \hat{y}_i|$ (constant width).
- **CQR (`CQRCalibrator`)**: Adaptive score $\max(\hat{q}_{\alpha/2,i} - y_i, y_i - \hat{q}_{1-\alpha/2,i})$.
- **Mondrian (`MondrianConformalCalibrator`)**: Stratifies scores by `liquidity_tier` with global-quantile fallback.

## 5. Empirical Results & Latency Benchmarks (`Total Runtime=8.56s` in Docker)
**Point Accuracy**:
- **Nominal (`n=600`)**: Analytical Baseline `MAE=4.0861`, `RMSE=5.3471`, `R^2=0.7609` vs. Hybrid HistGBT **`MAE=1.3254`**, **`RMSE=1.7943`**, **`R^2=0.9731`**.
- **Stressed (`n=500`, +50 bps)**: Analytical Baseline `MAE=21.8035`, `RMSE=24.7170`, `R^2=-2.0419` vs. Hybrid HistGBT **`MAE=13.1978`**, **`RMSE=16.4907`**, **`R^2=-0.3540`**.

**Uncertainty & Latency Summary**:

| Method | Regime & Level | MargCov | IlliqCov | Mean Width | Winkler Score | p50 Latency |
|---|---|---:|---:|---:|---:|---|
| Uncal. Gaussian | Nominal / Stressed | — | — | Constant | Higher | ~16–22 ms |
| Uncal. Quantile | Nominal / Stressed | — | — | Narrowest | Higher | ~39–46 ms |
| SCP | Stressed 95% | — | — | Constant | 381.029 | ~15–18 ms |
| CQR | Nominal / Stressed | — | — | Adaptive | Lower | ~39–47 ms |
| Mondrian (SCP) | Nominal / Stressed | — | — | Tier-scaled | Lower | ~15–18 ms |
| **Mondrian (CQR)** | **Nominal 90%** | **0.932** | **0.926** | **6.623** | **7.931** | **~42–47 ms** |
| **Mondrian (CQR)** | **Nominal 95%** | **0.975** | **0.977** | **8.895** | **9.814** | **~42–47 ms** |
| **Mondrian (CQR)** | **Stressed 95%** | **0.318** | **0.323** | **15.982** | **253.550** | **~40–47 ms** |

## 6. Invariants, Edge Cases & Stress/Scalability Trade-offs
All **32** invariant tests pass (math parity, 12-seed mean coverage, `np.inf` small-sample fallback, CSV leakage masking, extreme inputs, empty/single-row DataFrames, unseen tiers, identical scores). Vectorized NumPy cash-flow discounting + HistGBT histogram binning scales ~10x faster than row-by-row pricing. Under stressed spread shifts, exchangeability breaks (`MargCov=0.318`), though Mondrian CQR cuts Winkler penalty by **~33%** vs. SCP (`253.550` vs. `381.029`); restoring full stressed coverage requires Adaptive Conformal Inference (ACI) or online regime-conditional curves.

## 7. Reproducibility & Verification
`make run` and `make test` execute deterministically (`seed=42`) in Docker using `requirements.lock` (`Total Runtime=8.56s`, `32/32` tests).

## 8. AI Assistance Audit Log
Built with **Google Antigravity (Gemini)** and **Claude**. Concrete AI bugs caught and fixed during review:
1. `_conformal_quantile` originally clamped index to `n-1` when `k > n` instead of returning `np.inf`.
2. Stressed benchmark initially evaluated baseline pricing on the nominal curve instead of the live `+50 bps` stressed curve.
3. CSV `--input` fallback initially aliased `true_price = observed_price` without masking `observed_price` input features, causing target leakage.
4. Added `COPY README.md ./` to `Dockerfile`, pinned `requirements.lock`, and vectorized discounting (`56.65s` $\to$ `8.56s`).
