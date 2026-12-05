"""Benchmarking suite comparing uncalibrated baselines vs. SCP, CQR, and Mondrian conformal methods."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.conformal_calibrator import (
    CQRCalibrator,
    ConformalIntervals,
    MondrianConformalCalibrator,
    SplitConformalCalibrator,
)
from src.fixed_income_math import YieldCurve
from src.synthetic_market import MarketDataset, default_yield_curve, generate_synthetic_market
from src.valuation_model import HybridValuationModel


@dataclass(frozen=True)
class PointMetrics:
    """Point prediction accuracy metrics."""

    regime: str
    model_name: str
    mae: float
    rmse: float
    r2: float


@dataclass(frozen=True)
class UncertaintyMetrics:
    """Uncertainty quantification and latency metrics for a method, regime, and alpha."""

    regime: str
    alpha: float
    method: str
    marginal_coverage: float
    worst_group_coverage: float
    mean_width: float
    winkler_score: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    group_coverages: dict[str, float]


@dataclass(frozen=True)
class BenchmarkResult:
    """Complete benchmark output across regimes and confidence levels."""

    seed: int
    n_train: int
    n_cal: int
    n_test: int
    n_stressed: int
    runtime_seconds: float
    point_metrics: list[PointMetrics]
    uncertainty_metrics: list[UncertaintyMetrics]


def compute_point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    regime: str,
    model_name: str,
) -> PointMetrics:
    """Compute MAE, RMSE, and R^2 for point predictions."""
    y = np.asarray(y_true, dtype=np.float64)
    y_hat = np.asarray(y_pred, dtype=np.float64)
    err = y - y_hat
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return PointMetrics(regime=regime, model_name=model_name, mae=mae, rmse=rmse, r2=r2)


def compute_winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
    """Compute mean Winkler interval score (lower is better)."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    width = hi - lo
    penalty_low = np.where(y < lo, (2.0 / alpha) * (lo - y), 0.0)
    penalty_high = np.where(y > hi, (2.0 / alpha) * (y - hi), 0.0)
    return float(np.mean(width + penalty_low + penalty_high))


def _measure_latency_ms(fn: Callable[[], ConformalIntervals], n_runs: int = 15) -> tuple[float, float, float, ConformalIntervals]:
    """Measure p50, p95, p99 latency in milliseconds over repeated inference calls."""
    latencies: list[float] = []
    last_iv: ConformalIntervals | None = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        last_iv = fn()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    assert last_iv is not None
    arr = np.asarray(latencies, dtype=np.float64)
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)),
        last_iv,
    )


def _evaluate_uncertainty(
    y_true: np.ndarray,
    groups: np.ndarray,
    intervals: ConformalIntervals,
    *,
    regime: str,
    method: str,
    p50_ms: float,
    p95_ms: float,
    p99_ms: float,
) -> UncertaintyMetrics:
    """Compute marginal coverage, worst-group coverage, mean width, and Winkler score."""
    covered = (y_true >= intervals.lower) & (y_true <= intervals.upper)
    marginal_cov = float(np.mean(covered))

    group_covs: dict[str, float] = {}
    for g in np.unique(groups):
        mask = groups == g
        group_covs[str(g)] = float(np.mean(covered[mask]))
    worst_cov = min(group_covs.values()) if group_covs else marginal_cov

    mean_width = float(np.mean(intervals.widths))
    winkler = compute_winkler_score(y_true, intervals.lower, intervals.upper, intervals.alpha)

    return UncertaintyMetrics(
        regime=regime,
        alpha=intervals.alpha,
        method=method,
        marginal_coverage=marginal_cov,
        worst_group_coverage=worst_cov,
        mean_width=mean_width,
        winkler_score=winkler,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        p99_ms=p99_ms,
        group_coverages=group_covs,
    )


def run_benchmark_suite(
    *,
    n_samples: int = 3000,
    stressed_size: int = 500,
    seed: int = 42,
    alphas: tuple[float, ...] = (0.10, 0.05),
    latency_runs: int = 6,
    dataset: MarketDataset | None = None,
    use_observed_price: bool = True,
) -> BenchmarkResult:
    """Run end-to-end training, conformal calibration, and nominal vs. stressed benchmarking."""
    t_start = time.perf_counter()

    ds = (
        dataset
        if dataset is not None
        else generate_synthetic_market(n_samples=n_samples, seed=seed, stressed_size=stressed_size)
    )

    model = HybridValuationModel(
        curve=ds.curve,
        random_state=ds.seed,
        use_observed_price=use_observed_price,
    ).fit(ds.train)

    # Fit conformal calibrators on the held-out calibration split
    scp = SplitConformalCalibrator(alphas=alphas).fit_from_model(model, ds.calibration)
    cqr = CQRCalibrator(alphas=alphas).fit_from_model(model, ds.calibration)
    mondrian_scp = MondrianConformalCalibrator(alphas=alphas, mode="scp").fit_from_model(model, ds.calibration)
    mondrian_cqr = MondrianConformalCalibrator(alphas=alphas, mode="cqr").fit_from_model(model, ds.calibration)

    # Uncalibrated homoscedastic Gaussian residual std estimated on calibration split
    y_cal = ds.calibration["true_price"].to_numpy(dtype=np.float64)
    y_cal_pred = model.predict(ds.calibration)
    cal_sigma = float(np.std(y_cal - y_cal_pred, ddof=1))

    point_results: list[PointMetrics] = []
    uncertainty_results: list[UncertaintyMetrics] = []

    stressed_curve = default_yield_curve(shift_bps=50.0)
    regimes: tuple[tuple[str, pd.DataFrame, YieldCurve], ...] = (
        ("nominal", ds.test, ds.curve),
        ("stressed", ds.stressed, stressed_curve),
    )

    for regime_name, df_eval, eval_curve in regimes:
        y_true = df_eval["true_price"].to_numpy(dtype=np.float64)
        groups = df_eval["liquidity_tier"].astype(str).to_numpy()

        baseline_pred = model.predict_baseline(df_eval, curve=eval_curve)
        hybrid_pred = model.predict(df_eval, curve=eval_curve)

        point_results.append(
            compute_point_metrics(y_true, baseline_pred, regime=regime_name, model_name="Analytical Baseline")
        )
        point_results.append(
            compute_point_metrics(y_true, hybrid_pred, regime=regime_name, model_name="Hybrid HistGBT")
        )

        for alpha in alphas:
            z_val = float(norm.ppf(1.0 - alpha / 2.0))

            def _gauss_fn(a: float = alpha, z: float = z_val, c: YieldCurve = eval_curve) -> ConformalIntervals:
                pt = model.predict(df_eval, curve=c)
                lo = np.maximum(0.0, pt - z * cal_sigma)
                hi = pt + z * cal_sigma
                return ConformalIntervals(lower=lo, upper=hi, point=pt, alpha=a)

            def _uncal_q_fn(a: float = alpha, c: YieldCurve = eval_curve) -> ConformalIntervals:
                pt = model.predict(df_eval, curve=c)
                ql, qh = model.predict_interval_bounds(df_eval, alpha=a, curve=c)
                return ConformalIntervals(lower=np.maximum(0.0, ql), upper=qh, point=pt, alpha=a)

            def _scp_fn(a: float = alpha, c: YieldCurve = eval_curve) -> ConformalIntervals:
                pt = model.predict(df_eval, curve=c)
                return scp.predict_intervals(pt, alpha=a)

            def _cqr_fn(a: float = alpha, c: YieldCurve = eval_curve) -> ConformalIntervals:
                pt = model.predict(df_eval, curve=c)
                ql, qh = model.predict_interval_bounds(df_eval, alpha=a, curve=c)
                return cqr.predict_intervals(ql, qh, point_pred=pt, alpha=a)

            def _mond_scp_fn(a: float = alpha, c: YieldCurve = eval_curve) -> ConformalIntervals:
                pt = model.predict(df_eval, curve=c)
                return mondrian_scp.predict_intervals(groups, y_pred=pt, alpha=a)

            def _mond_cqr_fn(a: float = alpha, c: YieldCurve = eval_curve) -> ConformalIntervals:
                pt = model.predict(df_eval, curve=c)
                ql, qh = model.predict_interval_bounds(df_eval, alpha=a, curve=c)
                return mondrian_cqr.predict_intervals(groups, q_low=ql, q_high=qh, y_pred=pt, alpha=a)

            methods: tuple[tuple[str, Callable[[], ConformalIntervals]], ...] = (
                ("Uncalibrated Gaussian", _gauss_fn),
                ("Uncalibrated Quantile", _uncal_q_fn),
                ("SCP", _scp_fn),
                ("CQR", _cqr_fn),
                ("Mondrian (SCP)", _mond_scp_fn),
                ("Mondrian (CQR)", _mond_cqr_fn),
            )

            for method_name, fn in methods:
                p50, p95, p99, iv = _measure_latency_ms(fn, n_runs=latency_runs)
                uncertainty_results.append(
                    _evaluate_uncertainty(
                        y_true,
                        groups,
                        iv,
                        regime=regime_name,
                        method=method_name,
                        p50_ms=p50,
                        p95_ms=p95,
                        p99_ms=p99,
                    )
                )

    runtime = time.perf_counter() - t_start
    return BenchmarkResult(
        seed=ds.seed,
        n_train=len(ds.train),
        n_cal=len(ds.calibration),
        n_test=len(ds.test),
        n_stressed=len(ds.stressed),
        runtime_seconds=runtime,
        point_metrics=point_results,
        uncertainty_metrics=uncertainty_results,
    )
