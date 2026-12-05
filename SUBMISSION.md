# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Shruti Mehkarkar

**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10242

**GitHub Repository Link:** https://github.com/mehkarkarshruti/yubi-challenge-2

**Target Commit Hash:** 4c67e47ee37f775243fc722d2d80f227ebe65152

## 1. Problem Definition
Illiquid corporate bonds trade rarely, so marks are stale and noisy, with variance growing in staleness, duration and bid-ask width. The engine must output a fair-value point estimate plus a prediction interval with a mathematically sound coverage guarantee, including per liquidity tier (`liquid`, `semi_liquid`, `illiquid`), and must never emit NaN/Inf.

## 2. Solution Approach with Use Case
1. User runs `make run`: a seeded illiquid-bond market is generated (or a CSV is supplied via `--input`).
2. An analytical price is computed from a zero curve plus rating spread.
3. A gradient-boosted model learns the residual and conditional quantiles.
4. Conformal calibrators on a held-out split turn these into intervals with finite-sample coverage.
5. A report prints accuracy, coverage, width, Winkler score and latency, nominal vs stressed.

**Trade-off:** conformal prediction needs a dedicated calibration split (n=600) and assumes exchangeability, but needs no distributional assumptions. Under regime shift it loses coverage (Section 6).

## 3. User Interface
CLI only: `python -m src.main [--input data.csv]`. Without `true_price`, `observed_price` is the target and is masked from features to prevent leakage.

## 4. System Architecture & Technical Approach
**Formulation:** `ŷ(x) = f_base(x) + r̂(x)`, where `f_base` discounts cash flows at `exp(-(r(t)+s_rating)t)` on a synthetic zero curve. `r̂` is a `HistGradientBoostingRegressor` on `y − f_base`. Quantile models at τ ∈ {0.025, 0.05, 0.95, 0.975} give `q̂τ = f_base + r̂τ`, made non-crossing with `np.maximum.accumulate`.

**Conformal methods** (rank `k = ⌈(n+1)(1−α)⌉`; score quantile is +∞ if `k > n`):
- SCP: score `|y − ŷ|`, constant-width interval.
- CQR: score `max(q̂lo − y, y − q̂hi)`, adaptive width.
- Mondrian: per-tier quantiles, global fallback for small or unseen tiers.

**Why:** boosted trees handle mixed categorical/numeric features and heteroscedasticity cheaply. Cash flows are discounted via a padded NumPy matrix, not per-row loops. Brent root-finding gives YTM and Z-spread.

## 5. Invariants, Concurrency & Edge Conditions
32 tests (Docker, all passing):
- Price↔YTM and price↔Z-spread round trips within 1e-6; par pricing; strict price-yield monotonicity; DV01 equals finite difference.
- Mean coverage ≥ 1−α−0.01 across 12 seeds (SCP, CQR, Mondrian); interval width non-decreasing as α falls; illiquid-tier coverage.
- `k > n` returns +∞ (no silent under-coverage).
- NaN/±Inf marks, unknown rating/sector/tier, extreme staleness, empty and single-row frames, identical scores.
- Same seed gives identical metrics; CSV mode masks `observed_price`.

## 6. Empirical Benchmarks
Environment: Docker `python:3.11.11-slim`, `requirements.lock`, seed 42; train 1800 / cal 600 / test 600; stressed 500 (+50 bps curve, widened spreads and staleness; baseline priced on the live curve). Runtime 8.56 s.

| Regime | Method | MargCov | IlliqCov | Width | Winkler | p50 ms |
|---|---|---:|---:|---:|---:|---:|
| Nominal 90% | SCP | 0.927 | 0.891 | 6.704 | 8.264 | 11.3 |
| Nominal 90% | Mondrian CQR | 0.932 | 0.926 | 6.623 | 7.931 | 50.7 |
| Nominal 95% | Mondrian CQR | 0.975 | 0.977 | 8.895 | 9.814 | 29.9 |
| Stressed 95% | SCP | 0.190 | 0.180 | 8.523 | 381.0 | 10.6 |
| Stressed 95% | Mondrian CQR | 0.318 | 0.323 | 15.982 | 253.6 | 27.9 |

Point accuracy, nominal: baseline MAE 4.086 / R² 0.761 vs hybrid MAE 1.325 / R² 0.973. Stressed: baseline MAE 21.80 / R² −2.04 vs hybrid MAE 13.20 / R² −0.35. Mondrian CQR cuts stressed 95% Winkler by about 33% vs SCP. Latency is p50 over 6 runs on 600 bonds.

## 7. Trade-Off Analysis & Scalability Limits
- **Stress failure:** the shift breaks exchangeability, so nominal calibration under-covers (0.32 at 95%). Remedy: Adaptive Conformal Inference, updating α online from realized miscoverage, or regime-conditional recalibration.
- **Mondrian vs SCP:** better tier coverage, but small tiers get noisy quantiles (hence +∞ and fallback rules).
- **10× scale:** bottlenecks are the per-row Brent loop in the data generator, the per-row Python lookup in tier assignment, and five boosted models at inference. Remedy: vectorized solvers, integer tier codes, and batched stateless inference workers with cached calibration quantiles.

## 8. AI Assistance Audit Log
**Tools:** Google Antigravity (Gemini 4 Hydrogen, medium) for scaffolding and code; Claude (Anthropic) for review.
1. **Quantile clamp bug:** `_conformal_quantile` clamped the index to `n−1` when `k > n`, silently breaking the coverage guarantee for small tiers. Found in review; now returns +∞, tested by `test_small_sample_infinite_conformal_bound`.
2. **Stressed-curve mismatch:** stressed data was priced on a +50 bps curve but the baseline used the nominal curve, inflating error by construction. Fixed by passing the live curve through prediction.
3. **CSV leakage:** `--input` without `true_price` used `observed_price` as both target and feature. Fixed with feature masking and a test.