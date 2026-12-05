"""Pytest invariants for conformal calibration, subgroup coverage, numerical stability, and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from src.benchmarks import run_benchmark_suite
from src.main import _load_csv_dataset
from src.conformal_calibrator import (
    CQRCalibrator,
    MondrianConformalCalibrator,
    SplitConformalCalibrator,
    _conformal_quantile,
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


def test_small_sample_infinite_conformal_bound() -> None:
    """When ceil((n+1)*(1-alpha)) > n (e.g. n=10, alpha=0.05), conformal quantile must be +inf."""
    scores = np.linspace(0.5, 5.0, 10)
    assert np.isinf(_conformal_quantile(scores, alpha=0.05))

    y_cal = np.full(10, 100.0)
    y_pred_cal = y_cal + np.linspace(-2.0, 2.0, 10)
    scp = SplitConformalCalibrator(alphas=(0.05,)).fit(y_cal, y_pred_cal)
    iv = scp.predict_intervals(np.array([100.0, 102.0]), alpha=0.05)
    assert np.all(iv.lower == 0.0)
    assert np.all(np.isposinf(iv.upper))


@pytest.mark.parametrize("alpha", [0.10, 0.05])
def test_multi_seed_mean_coverage_across_12_seeds(alpha: float) -> None:
    """Mean empirical coverage across 12 independent seeds must be >= 1 - alpha - 0.01."""
    scp_covs: list[float] = []
    cqr_covs: list[float] = []
    mond_covs: list[float] = []

    for seed in range(1, 13):
        ds = generate_synthetic_market(n_samples=800, seed=seed, stressed_size=50)
        model = HybridValuationModel(curve=ds.curve, max_iter=80, random_state=seed).fit(ds.train)
        y_test = ds.test["true_price"].to_numpy(dtype=np.float64)
        g_test = ds.test["liquidity_tier"].astype(str).to_numpy()
        pt_test = model.predict(ds.test)
        q_lo, q_hi = model.predict_interval_bounds(ds.test, alpha=alpha)

        scp = SplitConformalCalibrator(alphas=(alpha,)).fit_from_model(model, ds.calibration)
        cqr = CQRCalibrator(alphas=(alpha,)).fit_from_model(model, ds.calibration)
        mond = MondrianConformalCalibrator(alphas=(alpha,), mode="cqr").fit_from_model(model, ds.calibration)

        scp_covs.append(float(evaluate_intervals(y_test, scp.predict_intervals(pt_test, alpha=alpha))["coverage"]))
        cqr_covs.append(
            float(evaluate_intervals(y_test, cqr.predict_intervals(q_lo, q_hi, point_pred=pt_test, alpha=alpha))["coverage"])
        )
        mond_covs.append(
            float(
                evaluate_intervals(
                    y_test,
                    mond.predict_intervals(g_test, q_low=q_lo, q_high=q_hi, y_pred=pt_test, alpha=alpha),
                )["coverage"]
            )
        )

    target = 1.0 - alpha - 0.01
    assert np.mean(scp_covs) >= target
    assert np.mean(cqr_covs) >= target
    assert np.mean(mond_covs) >= target


def test_edge_cases_empty_single_row_unseen_tier_identical_scores(
    market_and_model: tuple[MarketDataset, HybridValuationModel],
) -> None:
    """Verify empty DataFrame, single-row DataFrame, unseen liquidity tier, and identical scores."""
    ds, model = market_and_model

    # 1. Empty DataFrame
    empty_df = ds.test.iloc[:0].copy()
    assert model.predict_baseline(empty_df).size == 0
    assert model.predict(empty_df).size == 0
    q_empty = model.predict_quantiles(empty_df)
    assert all(v.size == 0 for v in q_empty.values())

    # 2. Single-row DataFrame
    single_df = ds.test.iloc[:1].copy()
    pt_single = model.predict(single_df)
    q_lo_s, q_hi_s = model.predict_interval_bounds(single_df, alpha=0.10)
    assert pt_single.shape == (1,) and np.isfinite(pt_single[0])
    assert q_lo_s.shape == (1,) and q_hi_s.shape == (1,) and q_lo_s[0] <= q_hi_s[0]

    # 3. Unseen liquidity tier falls back to global conformal quantile
    mond = MondrianConformalCalibrator(alphas=(0.10,), mode="scp").fit_from_model(model, ds.calibration)
    iv_unseen = mond.predict_intervals(np.array(["never_seen_tier"]), y_pred=pt_single, alpha=0.10)
    assert np.isclose(iv_unseen.widths[0], 2.0 * mond._global_q[0.10])

    # 4. All-identical nonconformity scores
    y_const = np.full(50, 100.0)
    y_hat_const = np.full(50, 98.5)
    scp_const = SplitConformalCalibrator(alphas=(0.10,)).fit(y_const, y_hat_const)
    assert np.isclose(scp_const.get_radius(0.10), 1.5)
    iv_const = scp_const.predict_intervals(np.array([100.0]), alpha=0.10)
    assert np.isclose(iv_const.lower[0], 98.5) and np.isclose(iv_const.upper[0], 101.5)


def test_csv_mode_without_true_price_masks_observed_features(
    market_and_model: tuple[MarketDataset, HybridValuationModel],
    tmp_path: pytest.TempPathFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CSV mode without true_price must mask observed_price features and emit a leakage warning."""
    ds, _ = market_and_model
    csv_df = ds.test.iloc[:80].drop(columns=["true_price"]).copy()
    csv_path = tmp_path / "no_true_price.csv"
    csv_df.to_csv(csv_path, index=False)

    csv_ds, used_fallback = _load_csv_dataset(str(csv_path), seed=42, stressed_size=30)
    captured = capsys.readouterr()
    assert used_fallback is True
    assert "masking 'observed_price' input features" in captured.out

    masked_model = HybridValuationModel(
        curve=csv_ds.curve,
        max_iter=50,
        random_state=42,
        use_observed_price=False,
    ).fit(csv_ds.train)
    baseline = masked_model.predict_baseline(csv_ds.test)
    feats = masked_model._build_features(csv_ds.test, baseline, fit_encoder=False)
    assert feats.shape[1] == 11  # 9 fundamental numeric features + 2 categorical features

    res = run_benchmark_suite(dataset=csv_ds, latency_runs=2, use_observed_price=False)
    assert all(np.isfinite(m.mae) and np.isfinite(m.rmse) for m in res.point_metrics)
    assert all(np.isfinite(u.marginal_coverage) for u in res.uncertainty_metrics)
