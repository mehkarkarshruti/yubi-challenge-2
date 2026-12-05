"""Pytest invariants for deterministic fixed-income pricing and risk sensitivities."""

from __future__ import annotations

import numpy as np
import pytest

from src.fixed_income_math import (
    BondSpec,
    YieldCurve,
    compute_sensitivities,
    price_from_curve,
    price_from_ytm,
    ytm_from_price,
    z_spread_from_price,
)


@pytest.mark.parametrize(
    ("coupon", "maturity", "frequency", "ytm"),
    [
        (0.05, 5.0, 2, 0.055),
        (0.03, 10.0, 2, 0.062),
        (0.08, 2.5, 4, 0.041),
        (0.00, 7.0, 1, 0.048),
        (0.065, 20.0, 12, 0.073),
    ],
)
def test_price_yield_round_trip_parity(coupon: float, maturity: float, frequency: int, ytm: float) -> None:
    """Price -> YTM -> Price and YTM -> Price -> YTM must agree within 1e-6."""
    bond = BondSpec(coupon_rate=coupon, maturity_years=maturity, face_value=100.0, frequency=frequency)
    px = price_from_ytm(bond, ytm)
    solved_ytm = ytm_from_price(bond, px)
    re_priced = price_from_ytm(bond, solved_ytm)
    assert abs(solved_ytm - ytm) < 1e-6
    assert abs(re_priced - px) < 1e-6


def test_curve_z_spread_round_trip_parity() -> None:
    """Price -> Z-spread -> Price on a YieldCurve must agree within 1e-6."""
    curve = YieldCurve(
        tenors=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 30.0]),
        zero_rates=np.array([0.038, 0.040, 0.042, 0.044, 0.046, 0.048]),
    )
    bond = BondSpec(coupon_rate=0.0525, maturity_years=7.5, face_value=100.0, frequency=2)
    true_spread_bps = 185.5
    px = price_from_curve(bond, curve, spread_bps=true_spread_bps)
    solved_spread = z_spread_from_price(bond, curve, px)
    re_priced = price_from_curve(bond, curve, spread_bps=solved_spread)
    assert abs(solved_spread - true_spread_bps) < 1e-6
    assert abs(re_priced - px) < 1e-6


@pytest.mark.parametrize("frequency", [1, 2, 4, 12])
def test_strict_monotonicity_price_vs_yield(frequency: int) -> None:
    """Bond price must strictly decrease as YTM increases."""
    bond = BondSpec(coupon_rate=0.05, maturity_years=8.0, face_value=100.0, frequency=frequency)
    yields = np.linspace(-0.02, 0.25, 25)
    prices = np.array([price_from_ytm(bond, float(y)) for y in yields])
    assert np.all(np.diff(prices) < 0.0)


@pytest.mark.parametrize(
    ("coupon", "maturity", "frequency"),
    [
        (0.04, 3.0, 1),
        (0.055, 5.0, 2),
        (0.06, 10.0, 4),
        (0.072, 4.0, 12),
    ],
)
def test_par_bond_pricing_when_coupon_equals_yield(coupon: float, maturity: float, frequency: int) -> None:
    """On coupon payment dates (integer periods), coupon == ytm implies price == face_value."""
    bond = BondSpec(coupon_rate=coupon, maturity_years=maturity, face_value=100.0, frequency=frequency)
    px = price_from_ytm(bond, ytm=coupon)
    assert abs(px - bond.face_value) < 1e-9


@pytest.mark.parametrize(
    ("coupon", "maturity", "ytm"),
    [
        (0.04, 2.0, 0.05),
        (0.06, 10.0, 0.045),
        (0.00, 15.0, 0.06),
    ],
)
def test_positive_durations_and_convexity(coupon: float, maturity: float, ytm: float) -> None:
    """Macaulay duration, modified duration, DV01, and convexity must be strictly positive."""
    bond = BondSpec(coupon_rate=coupon, maturity_years=maturity, face_value=100.0, frequency=2)
    sens = compute_sensitivities(bond, ytm)
    assert sens.price > 0.0
    assert sens.macaulay_duration > 0.0
    assert sens.modified_duration > 0.0
    assert sens.macaulay_duration >= sens.modified_duration if ytm >= 0.0 else True
    assert sens.dv01 > 0.0
    assert sens.convexity > 0.0


@pytest.mark.parametrize(
    ("coupon", "maturity", "ytm"),
    [
        (0.045, 3.0, 0.05),
        (0.06, 7.0, 0.065),
        (0.03, 15.0, 0.055),
    ],
)
def test_dv01_matches_finite_difference(coupon: float, maturity: float, ytm: float) -> None:
    """Analytical DV01 must closely match central finite-difference price sensitivity for a 1bp shift."""
    bond = BondSpec(coupon_rate=coupon, maturity_years=maturity, face_value=100.0, frequency=2)
    sens = compute_sensitivities(bond, ytm)
    dy = 1e-4  # 1 basis point
    px_up = price_from_ytm(bond, ytm + dy)
    px_dn = price_from_ytm(bond, ytm - dy)
    fd_dv01 = (px_dn - px_up) / 2.0
    assert abs(sens.dv01 - fd_dv01) < 1e-5
