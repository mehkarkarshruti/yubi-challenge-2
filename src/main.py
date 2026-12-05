"""Single-command CLI entrypoint for illiquid bond valuation and conformal uncertainty benchmarking."""

from __future__ import annotations

import argparse
from typing import Sequence

from src.benchmarks import BenchmarkResult, PointMetrics, UncertaintyMetrics, run_benchmark_suite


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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run illiquid corporate bond valuation and conformal uncertainty benchmarks."
    )
    parser.add_argument("--n-samples", type=int, default=3000, help="Total nominal dataset size.")
    parser.add_argument("--stressed-size", type=int, default=500, help="Stressed-regime dataset size.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--latency-runs", type=int, default=15, help="Repeated inference runs for latency percentiles.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute end-to-end pipeline and print formatted summary tables."""
    args = parse_args(argv)
    result = run_benchmark_suite(
        n_samples=args.n_samples,
        stressed_size=args.stressed_size,
        seed=args.seed,
        latency_runs=args.latency_runs,
    )
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
