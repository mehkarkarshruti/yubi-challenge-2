"""Seeded synthetic illiquid corporate bond market generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.fixed_income_math import (
    BondSpec,
    YieldCurve,
    compute_sensitivities,
    price_from_curve,
    ytm_from_price,
)

CREDIT_RATINGS: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")

RATING_BASE_SPREADS_BPS: dict[str, float] = {
    "AAA": 35.0,
    "AA": 60.0,
    "A": 95.0,
    "BBB": 155.0,
    "BB": 285.0,
    "B": 460.0,
    "CCC": 820.0,
}

RATING_PROBS: np.ndarray = np.array([0.05, 0.10, 0.20, 0.30, 0.18, 0.12, 0.05], dtype=np.float64)

SECTORS: tuple[str, ...] = (
    "Financials",
    "Industrials",
    "Utilities",
    "Technology",
    "Energy",
    "Healthcare",
    "Consumer",
)

SECTOR_SPREAD_ADJ_BPS: dict[str, float] = {
    "Financials": 10.0,
    "Industrials": 5.0,
    "Utilities": -10.0,
    "Technology": -5.0,
    "Energy": 35.0,
    "Healthcare": 0.0,
    "Consumer": 15.0,
}

LIQUIDITY_TIERS: tuple[str, ...] = ("liquid", "semi_liquid", "illiquid")


@dataclass(frozen=True)
class MarketDataset:
    """Deterministic train/calibration/test splits and stressed-spread regime slice."""

    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    stressed: pd.DataFrame
    curve: YieldCurve
    seed: int


def default_yield_curve(shift_bps: float = 0.0) -> YieldCurve:
    """Return a realistic upward-sloping sovereign zero-coupon yield curve."""
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0], dtype=np.float64)
    base_rates = np.array(
        [0.038, 0.039, 0.040, 0.041, 0.042, 0.0435, 0.045, 0.0465, 0.0485, 0.049],
        dtype=np.float64,
    )
    shifted = np.clip(base_rates + shift_bps * 1e-4, 0.001, 0.25)
    return YieldCurve(tenors=tenors, zero_rates=shifted)


def assign_liquidity_tier(
    days_since_last_trade: np.ndarray,
    bid_ask_spread_bps: np.ndarray,
) -> np.ndarray:
    """Classify bonds into discrete liquidity tiers based on staleness and bid-ask width."""
    days = np.asarray(days_since_last_trade, dtype=np.float64)
    bas = np.asarray(bid_ask_spread_bps, dtype=np.float64)
    score = np.log1p(np.maximum(days, 0.0)) + 0.015 * np.maximum(bas, 0.0)
    tiers = np.full(days.shape, "semi_liquid", dtype=object)
    tiers[score < 2.6] = "liquid"
    tiers[score >= 4.4] = "illiquid"
    return tiers


def _generate_bond_population(
    n_samples: int,
    rng: np.random.Generator,
    curve: YieldCurve,
    *,
    stressed: bool = False,
) -> pd.DataFrame:
    """Generate a population of corporate bonds with true fair values and staleness noise."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")

    ratings = rng.choice(CREDIT_RATINGS, size=n_samples, p=RATING_PROBS)
    sectors = rng.choice(SECTORS, size=n_samples)

    # Tenor in years: mix of short, belly, and long-dated corporate maturities
    maturity_years = np.round(rng.uniform(0.75, 25.0, size=n_samples), 2)

    # Issue size in $MM (log-normal; smaller issues are less liquid)
    issue_size_mm = np.round(np.clip(rng.lognormal(mean=6.0, sigma=0.85, size=n_samples), 25.0, 5000.0), 1)

    # Days since last trade: right-skewed with heavy illiquid tail
    raw_days = rng.exponential(scale=28.0, size=n_samples)
    heavy_tail_mask = rng.random(n_samples) < 0.20
    raw_days[heavy_tail_mask] += rng.uniform(60.0, 300.0, size=int(np.sum(heavy_tail_mask)))
    if stressed:
        raw_days = raw_days * 1.6 + rng.uniform(5.0, 30.0, size=n_samples)
    days_since_last_trade = np.round(np.clip(raw_days, 0.0, 730.0), 1)

    rating_idx = np.array([CREDIT_RATINGS.index(r) for r in ratings], dtype=np.float64)
    base_spreads = np.array([RATING_BASE_SPREADS_BPS[r] for r in ratings], dtype=np.float64)
    sector_adj = np.array([SECTOR_SPREAD_ADJ_BPS[s] for s in sectors], dtype=np.float64)

    # Smaller issue size & longer tenor carry an illiquidity/term premium
    size_premium_bps = 45.0 * np.maximum(0.0, np.log(500.0 / issue_size_mm))
    term_premium_bps = 2.5 * np.sqrt(maturity_years) * (1.0 + 0.25 * rating_idx)
    idiosyncratic_bps = rng.normal(loc=0.0, scale=18.0 + 5.0 * rating_idx, size=n_samples)

    true_spread_bps = base_spreads + sector_adj + size_premium_bps + term_premium_bps + idiosyncratic_bps
    if stressed:
        # Stress multiplier widens lower-quality and illiquid spreads nonlinearly
        stress_mult = 1.45 + 0.12 * rating_idx + 0.08 * np.log1p(days_since_last_trade / 30.0)
        true_spread_bps = true_spread_bps * stress_mult + rng.uniform(35.0, 120.0, size=n_samples)

    true_spread_bps = np.clip(true_spread_bps, 5.0, 3500.0)

    # Coupon roughly anchored near par at issuance with historical dispersion
    curve_rates = np.asarray(curve.zero_rate(maturity_years), dtype=np.float64)
    coupon_rate = np.clip(
        curve_rates + base_spreads * 1e-4 + rng.normal(0.0, 0.012, size=n_samples),
        0.005,
        0.16,
    )
    coupon_rate = np.round(coupon_rate, 4)

    # Bid-ask spread widens with credit risk, staleness, and small issue size
    bid_ask_base = 8.0 + 0.12 * base_spreads + 1.8 * np.sqrt(days_since_last_trade) + 0.5 * size_premium_bps
    if stressed:
        bid_ask_base = bid_ask_base * 1.75 + 25.0
    bid_ask_spread_bps = np.round(
        np.clip(bid_ask_base * rng.uniform(0.75, 1.35, size=n_samples), 2.0, 1200.0),
        2,
    )

    true_prices = np.empty(n_samples, dtype=np.float64)
    true_ytms = np.empty(n_samples, dtype=np.float64)
    mod_durations = np.empty(n_samples, dtype=np.float64)
    dv01s = np.empty(n_samples, dtype=np.float64)
    convexities = np.empty(n_samples, dtype=np.float64)

    for i in range(n_samples):
        bond = BondSpec(
            coupon_rate=float(coupon_rate[i]),
            maturity_years=float(maturity_years[i]),
            face_value=100.0,
            frequency=2,
        )
        px = price_from_curve(bond, curve, spread_bps=float(true_spread_bps[i]))
        px = float(np.clip(px, 1.0, 250.0))
        true_prices[i] = px
        ytm = ytm_from_price(bond, px, ytm_bounds=(-0.50, 2.50))
        sens = compute_sensitivities(bond, ytm)
        true_ytms[i] = sens.ytm
        mod_durations[i] = sens.modified_duration
        dv01s[i] = sens.dv01
        convexities[i] = sens.convexity

    # Heteroscedastic staleness noise: grows with sqrt(days_since_last_trade), duration, and bid-ask width
    staleness_factor = np.sqrt(np.maximum(days_since_last_trade, 0.0) + 1.0)
    noise_scale = (
        0.08
        + 0.035 * staleness_factor * np.maximum(mod_durations, 0.5)
        + 0.008 * bid_ask_spread_bps * (1.0 + 0.05 * mod_durations)
    )
    if stressed:
        noise_scale *= 1.35

    staleness_noise = rng.normal(loc=0.0, scale=noise_scale, size=n_samples)
    observed_price = np.clip(true_prices + staleness_noise, 1.0, 250.0)
    liquidity_tier = assign_liquidity_tier(days_since_last_trade, bid_ask_spread_bps)

    df = pd.DataFrame(
        {
            "coupon_rate": coupon_rate,
            "maturity_years": maturity_years,
            "credit_rating": ratings,
            "sector": sectors,
            "issue_size_mm": issue_size_mm,
            "days_since_last_trade": days_since_last_trade,
            "bid_ask_spread_bps": bid_ask_spread_bps,
            "liquidity_tier": liquidity_tier,
            "observed_price": np.round(observed_price, 6),
            "true_spread_bps": np.round(true_spread_bps, 4),
            "true_ytm": np.round(true_ytms, 6),
            "modified_duration": np.round(mod_durations, 6),
            "dv01": np.round(dv01s, 6),
            "convexity": np.round(convexities, 6),
            "true_price": np.round(true_prices, 6),
        }
    )

    # Guarantee zero NaN/Inf across all numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if not np.all(np.isfinite(df[numeric_cols].to_numpy(dtype=np.float64))):
        raise RuntimeError("Generated synthetic market contains non-finite values.")

    return df


def generate_synthetic_market(
    n_samples: int = 3000,
    seed: int = 42,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
    stressed_size: int = 500,
    curve: YieldCurve | None = None,
) -> MarketDataset:
    """Generate deterministic train, calibration, test, and stressed-regime bond datasets."""
    if n_samples < 30:
        raise ValueError("n_samples must be at least 30 for valid splits.")
    if not (0.0 < train_frac < 1.0 and 0.0 < cal_frac < 1.0 and train_frac + cal_frac < 1.0):
        raise ValueError("train_frac and cal_frac must be in (0, 1) and sum to less than 1.0.")
    if stressed_size <= 0:
        raise ValueError("stressed_size must be positive.")

    active_curve = curve if curve is not None else default_yield_curve()
    rng = np.random.default_rng(seed)

    full_df = _generate_bond_population(n_samples, rng, active_curve, stressed=False)
    perm = rng.permutation(n_samples)
    shuffled = full_df.iloc[perm].reset_index(drop=True)

    n_train = int(round(n_samples * train_frac))
    n_cal = int(round(n_samples * cal_frac))
    if n_train < 1 or n_cal < 1 or (n_samples - n_train - n_cal) < 1:
        raise ValueError("Split sizes must each contain at least 1 sample.")

    train_df = shuffled.iloc[:n_train].reset_index(drop=True)
    cal_df = shuffled.iloc[n_train : n_train + n_cal].reset_index(drop=True)
    test_df = shuffled.iloc[n_train + n_cal :].reset_index(drop=True)

    stressed_curve = default_yield_curve(shift_bps=50.0)
    stressed_df = _generate_bond_population(stressed_size, rng, stressed_curve, stressed=True)

    return MarketDataset(
        train=train_df,
        calibration=cal_df,
        test=test_df,
        stressed=stressed_df,
        curve=active_curve,
        seed=seed,
    )
