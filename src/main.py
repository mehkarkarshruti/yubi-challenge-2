"""Single-command CLI entrypoint for illiquid bond valuation and conformal uncertainty benchmarking."""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np
import pandas as pd

from src.benchmarks import BenchmarkResult, PointMetrics, UncertaintyMetrics, run_benchmark_suite
from src.synthetic_market import MarketDataset, assign_liquidity_tier, default_yield_curve, generate_synthetic_market

REQUIRED_BOND_COLUMNS: tuple[str, ...] = (
    "coupon_rate",
    "maturity_years",
    "credit_rating",
    "sector",
    "issue_size_mm",
    "days_since_last_trade",
    "bid_ask_spread_bps",
)


def _format_point_table(rows: list[PointMetrics]) -> str:
    """Format point accuracy metrics into an aligned CLI table."""
    header = f"{'Regime':<10} | {'Model':<22} | {'MAE':>8} | {'RMSE':>8} | {'R^2':>8}"
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for r in rows:
        lines.append(f"{r.regime:<10} | {r.model_name:<22} | {r.mae:8.4f} | {r.rmse:8.4f} | {r.r2:8.4f}")
    lines.append(sep)
    return "\n".join(lines)


def _format_uncertainty_table(rows: list[UncertaintyMetrics], alpha: float) -> str:
    """Format uncertainty and latency metrics for a given miscoverage alpha."""
    conf_pct = int(round((1.0 - alpha) * 100))
    title = f"Uncertainty & Latency Summary ({conf_pct}% Confidence, alpha={alpha:.2f})"
    header = (
        f"{'Regime':<9} | {'Method':<22} | {'MargCov':>7} | {'WorstGrp':>8} | "
        f"{'Width':>7} | {'Winkler':>8} | {'p50(ms)':>7} | {'p95(ms)':>7} | {'p99(ms)':>7}"
    )
    sep = "-" * len(header)
    lines = [title, sep, header, sep]
    for r in rows:
        lines.append(
            f"{r.regime:<9} | {r.method:<22} | {r.marginal_coverage:7.3f} | "
            f"{r.worst_group_coverage:8.3f} | {r.mean_width:7.3f} | {r.winkler_score:8.3f} | "
            f"{r.p50_ms:7.2f} | {r.p95_ms:7.2f} | {r.p99_ms:7.2f}"
        )
    lines.append(sep)
    return "\n".join(lines)


def _format_group_coverage_table(rows: list[UncertaintyMetrics], alpha: float) -> str:
    """Format per-liquidity-tier coverage breakdown for a given alpha."""
    conf_pct = int(round((1.0 - alpha) * 100))
    tiers = ("liquid", "semi_liquid", "illiquid")
    title = f"Liquidity-Tier Coverage Breakdown ({conf_pct}% Confidence, alpha={alpha:.2f})"
    header = f"{'Regime':<9} | {'Method':<22} | {'liquid':>8} | {'semi_liq':>8} | {'illiquid':>8}"
    sep = "-" * len(header)
    lines = [title, sep, header, sep]
    for r in rows:
        vals = [f"{r.group_coverages[t]:8.3f}" if t in r.group_coverages else f"{'N/A':>8}" for t in tiers]
        lines.append(f"{r.regime:<9} | {r.method:<22} | {vals[0]} | {vals[1]} | {vals[2]}")
    lines.append(sep)
    return "\n".join(lines)


def format_report(result: BenchmarkResult) -> str:
    """Render full formatted benchmark report."""
    sections: list[str] = [
        "Illiquid Asset Valuation & Conformal Uncertainty Calibration",
        (
            f"Seed={result.seed} | Splits: train={result.n_train}, cal={result.n_cal}, "
            f"test={result.n_test}, stressed={result.n_stressed} | "
            f"Total Runtime={result.runtime_seconds:.2f}s"
        ),
        "",
        "Point Valuation Accuracy",
        _format_point_table(result.point_metrics),
    ]

    for alpha in (0.10, 0.05):
        filtered = [r for r in result.uncertainty_metrics if abs(r.alpha - alpha) < 1e-9]
        if filtered:
            sections.append("")
            sections.append(_format_uncertainty_table(filtered, alpha))
            sections.append("")
            sections.append(_format_group_coverage_table(filtered, alpha))

    return "\n".join(sections)


def _load_csv_dataset(csv_path: str, seed: int, stressed_size: int) -> tuple[MarketDataset, bool]:
    """Load out-of-sample CSV bond dataset and split into train/cal/test with synthetic stressed slice."""
    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_BOND_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    used_observed_fallback = False
    if "true_price" not in df.columns:
        if "observed_price" not in df.columns:
            raise ValueError("Input CSV must contain either 'true_price' or 'observed_price'.")
        print(
            "WARNING: 'true_price' column not found in CSV; using 'observed_price' as target "
            "and masking 'observed_price' input features to prevent target leakage."
        )
        df["true_price"] = df["observed_price"]
        used_observed_fallback = True
    if "observed_price" not in df.columns:
        df["observed_price"] = df["true_price"]
    if "liquidity_tier" not in df.columns:
        df["liquidity_tier"] = assign_liquidity_tier(
            df["days_since_last_trade"].to_numpy(dtype=np.float64),
            df["bid_ask_spread_bps"].to_numpy(dtype=np.float64),
        )

    n = len(df)
    if n < 30:
        raise ValueError("Input CSV must contain at least 30 rows for train/calibration/test splits.")

    rng = np.random.default_rng(seed)
    shuffled = df.iloc[rng.permutation(n)].reset_index(drop=True)
    n_train = int(round(n * 0.60))
    n_cal = int(round(n * 0.20))

    synthetic_ref = generate_synthetic_market(n_samples=100, seed=seed, stressed_size=stressed_size)
    dataset = MarketDataset(
        train=shuffled.iloc[:n_train].reset_index(drop=True),
        calibration=shuffled.iloc[n_train : n_train + n_cal].reset_index(drop=True),
        test=shuffled.iloc[n_train + n_cal :].reset_index(drop=True),
        stressed=synthetic_ref.stressed,
        curve=default_yield_curve(),
        seed=seed,
    )
    return dataset, used_observed_fallback


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run illiquid corporate bond valuation and conformal uncertainty benchmarks."
    )
    parser.add_argument("--input", type=str, default=None, help="Optional path to input bond CSV dataset.")
    parser.add_argument("--n-samples", type=int, default=3000, help="Total nominal dataset size.")
    parser.add_argument("--stressed-size", type=int, default=500, help="Stressed-regime dataset size.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--latency-runs", type=int, default=6, help="Repeated inference runs for latency percentiles.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute end-to-end pipeline and print formatted summary tables."""
    args = parse_args(argv)
    if args.input:
        dataset, used_observed_fallback = _load_csv_dataset(args.input, args.seed, args.stressed_size)
        use_observed_price = not used_observed_fallback
    else:
        dataset = None
        use_observed_price = True
    result = run_benchmark_suite(
        n_samples=args.n_samples,
        stressed_size=args.stressed_size,
        seed=args.seed,
        latency_runs=args.latency_runs,
        dataset=dataset,
        use_observed_price=use_observed_price,
    )
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
