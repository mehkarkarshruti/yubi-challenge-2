"""Pytest invariants for conformal calibration, subgroup coverage, numerical stability, and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from src.benchmarks import run_benchmark_suite
from src.conformal_calibrator import (
    CQRCalibrator,
    MondrianConformalCalibrator,
    SplitConformalCalibrator,
    evaluate_intervals,
)
from src.synthetic_market import MarketDataset, generate_synthetic_market
from src.valuation_model import HybridValuationModel


@pytest.fixture(scope="module")
def market_and_model() -> tuple[MarketDataset, HybridValuationModel]:
    """Shared deterministic market dataset and fitted hybrid valuation model."""
    ds = generate_synthetic_market(n_samples=2500, seed=42, stressed_size=400)
    model = HybridValuationModel(curve=ds.curve, random_state=ds.seed).fit(ds.train)
    return ds, model


@pytest.mark.parametrize("alpha", [0.10, 0.05])
def test_empirical_coverage_guarantees(
    market_and_model: tuple[MarketDataset, HybridValuationModel],
    alpha: float,
) -> None:
    """Conformal calibrators must achieve empirical coverage >= 1 - alpha - tolerance on nominal test."""
    ds, model = market_and_model
    tolerance = 0.035

    y_test = ds.test["true_price"].to_numpy(dtype=np.float64)
    g_test = ds.test["liquidity_tier"].astype(str).to_numpy()
    pt_test = model.predict(ds.test)
    q_low, q_high = model.predict_interval_bounds(ds.test, alpha=alpha)

    scp = SplitConformalCalibrator().fit_from_model(model, ds.calibration)
    cqr = CQRCalibrator().fit_from_model(model, ds.calibration)
    mond_scp = MondrianConformalCalibrator(mode="scp").fit_from_model(model, ds.calibration)
    mond_cqr = MondrianConformalCalibrator(mode="cqr").fit_from_model(model, ds.calibration)

    intervals_map = {
        "SCP": scp.predict_intervals(pt_test, alpha=alpha),
        "CQR": cqr.predict_intervals(q_low, q_high, point_pred=pt_test, alpha=alpha),
        "Mondrian-SCP": mond_scp.predict_intervals(g_test, y_pred=pt_test, alpha=alpha),
        "Mondrian-CQR": mond_cqr.predict_intervals(g_test, q_low=q_low, q_high=q_high, y_pred=pt_test, alpha=alpha),
    }

    for name, iv in intervals_map.items():
        metrics = evaluate_intervals(y_test, iv)
        cov = float(metrics["coverage"])  # type: ignore[arg-type]
        assert cov >= (1.0 - alpha - tolerance), f"{name} coverage {cov:.3f} below target at alpha={alpha}"


def test_interval_width_monotonicity_across_alpha(
    market_and_model: tuple[MarketDataset, HybridValuationModel],
) -> None:
    """95% intervals (alpha=0.05) must be at least as wide on average as 90% intervals (alpha=0.10)."""
    ds, model = market_and_model
    g_test = ds.test["liquidity_tier"].astype(str).to_numpy()
    pt_test = model.predict(ds.test)

    q90_lo, q90_hi = model.predict_interval_bounds(ds.test, alpha=0.10)
    q95_lo, q95_hi = model.predict_interval_bounds(ds.test, alpha=0.05)

    scp = SplitConformalCalibrator().fit_from_model(model, ds.calibration)
    cqr = CQRCalibrator().fit_from_model(model, ds.calibration)
    mond_scp = MondrianConformalCalibrator(mode="scp").fit_from_model(model, ds.calibration)
    mond_cqr = MondrianConformalCalibrator(mode="cqr").fit_from_model(model, ds.calibration)

    assert scp.get_radius(0.05) >= scp.get_radius(0.10)
    assert np.mean(scp.predict_intervals(pt_test, alpha=0.05).widths) >= np.mean(
        scp.predict_intervals(pt_test, alpha=0.10).widths
    )
    assert np.mean(cqr.predict_intervals(q95_lo, q95_hi, point_pred=pt_test, alpha=0.05).widths) >= np.mean(
        cqr.predict_intervals(q90_lo, q90_hi, point_pred=pt_test, alpha=0.10).widths
    )
    assert np.mean(mond_scp.predict_intervals(g_test, y_pred=pt_test, alpha=0.05).widths) >= np.mean(
        mond_scp.predict_intervals(g_test, y_pred=pt_test, alpha=0.10).widths
    )
    assert np.mean(
        mond_cqr.predict_intervals(g_test, q_low=q95_lo, q_high=q95_hi, y_pred=pt_test, alpha=0.05).widths
    ) >= np.mean(mond_cqr.predict_intervals(g_test, q_low=q90_lo, q_high=q90_hi, y_pred=pt_test, alpha=0.10).widths)


@pytest.mark.parametrize("alpha", [0.10, 0.05])
def test_mondrian_subgroup_coverage_on_illiquid_bonds(
    market_and_model: tuple[MarketDataset, HybridValuationModel],
    alpha: float,
) -> None:
    """Mondrian calibration must maintain conditional coverage on the illiquid bond subgroup."""
    ds, model = market_and_model
    y_test = ds.test["true_price"].to_numpy(dtype=np.float64)
    g_test = ds.test["liquidity_tier"].astype(str).to_numpy()
    pt_test = model.predict(ds.test)
    q_low, q_high = model.predict_interval_bounds(ds.test, alpha=alpha)

    mond_scp = MondrianConformalCalibrator(mode="scp").fit_from_model(model, ds.calibration)
    mond_cqr = MondrianConformalCalibrator(mode="cqr").fit_from_model(model, ds.calibration)

    for mode_name, iv in (
        ("Mondrian-SCP", mond_scp.predict_intervals(g_test, y_pred=pt_test, alpha=alpha)),
        ("Mondrian-CQR", mond_cqr.predict_intervals(g_test, q_low=q_low, q_high=q_high, y_pred=pt_test, alpha=alpha)),
    ):
        metrics = evaluate_intervals(y_test, iv, groups=g_test)
        per_group = metrics["per_group"]  # type: ignore[index]
        assert "illiquid" in per_group
        illiquid_cov = float(per_group["illiquid"]["coverage"])
        assert illiquid_cov >= (1.0 - alpha - 0.05), (
            f"{mode_name} illiquid subgroup coverage {illiquid_cov:.3f} too low at alpha={alpha}"
        )


def test_zero_nan_inf_on_extreme_illiquidity_inputs(
    market_and_model: tuple[MarketDataset, HybridValuationModel],
) -> None:
    """Model and conformal calibrators must produce finite, non-crossing bounds on extreme/corrupted inputs."""
    ds, model = market_and_model
    extreme = ds.test.iloc[:15].copy().reset_index(drop=True)
    extreme["days_since_last_trade"] = 10000.0
    extreme["bid_ask_spread_bps"] = 10000.0
    extreme["issue_size_mm"] = 0.001
    extreme.loc[0, "observed_price"] = np.nan
    extreme.loc[1, "observed_price"] = np.inf
    extreme.loc[2, "observed_price"] = -np.inf
    extreme.loc[3, "days_since_last_trade"] = np.nan
    extreme.loc[4, "bid_ask_spread_bps"] = np.inf
    extreme.loc[5, "credit_rating"] = "UNRATED"
    extreme.loc[6, "sector"] = "SpaceMining"
    extreme.loc[7, "liquidity_tier"] = "frozen_tier"

    pt = model.predict(extreme)
    q_lo, q_hi = model.predict_interval_bounds(extreme, alpha=0.10)
    assert np.all(np.isfinite(pt))
    assert np.all(np.isfinite(q_lo)) and np.all(np.isfinite(q_hi))
    assert np.all(q_lo <= q_hi)

    scp = SplitConformalCalibrator().fit_from_model(model, ds.calibration)
    cqr = CQRCalibrator().fit_from_model(model, ds.calibration)
    mond_cqr = MondrianConformalCalibrator(mode="cqr").fit_from_model(model, ds.calibration)

    groups = extreme["liquidity_tier"].astype(str).to_numpy()
    for iv in (
        scp.predict_intervals(pt, alpha=0.10),
        cqr.predict_intervals(q_lo, q_hi, point_pred=pt, alpha=0.10),
        mond_cqr.predict_intervals(groups, q_low=q_lo, q_high=q_hi, y_pred=pt, alpha=0.10),
    ):
        assert np.all(np.isfinite(iv.lower))
        assert np.all(np.isfinite(iv.upper))
        assert np.all(np.isfinite(iv.point))
        assert np.all(iv.lower >= 0.0)
        assert np.all(iv.lower <= iv.upper)


def test_deterministic_seed_reproducibility() -> None:
    """Identical seeds must yield identical datasets and benchmark metrics."""
    ds_a = generate_synthetic_market(n_samples=600, seed=123, stressed_size=120)
    ds_b = generate_synthetic_market(n_samples=600, seed=123, stressed_size=120)

    assert ds_a.train.equals(ds_b.train)
    assert ds_a.calibration.equals(ds_b.calibration)
    assert ds_a.test.equals(ds_b.test)
    assert ds_a.stressed.equals(ds_b.stressed)

    res_a = run_benchmark_suite(dataset=ds_a, latency_runs=3)
    res_b = run_benchmark_suite(dataset=ds_b, latency_runs=3)

    assert res_a.point_metrics == res_b.point_metrics
    for u_a, u_b in zip(res_a.uncertainty_metrics, res_b.uncertainty_metrics, strict=True):
        assert u_a.regime == u_b.regime
        assert u_a.alpha == u_b.alpha
        assert u_a.method == u_b.method
        assert u_a.marginal_coverage == u_b.marginal_coverage
        assert u_a.worst_group_coverage == u_b.worst_group_coverage
        assert u_a.mean_width == u_b.mean_width
        assert u_a.winkler_score == u_b.winkler_score
