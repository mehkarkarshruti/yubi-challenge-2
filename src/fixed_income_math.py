"""Deterministic fixed-income pricing, yield-curve, and risk-sensitivity primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
from scipy.optimize import brentq

ArrayLike = Union[float, np.ndarray]


@dataclass(frozen=True)
class YieldCurve:
    """Zero-coupon continuously compounded yield curve with linear rate interpolation."""

    tenors: np.ndarray
    zero_rates: np.ndarray

    def __post_init__(self) -> None:
        tenors = np.asarray(self.tenors, dtype=np.float64)
        rates = np.asarray(self.zero_rates, dtype=np.float64)
        if tenors.ndim != 1 or rates.ndim != 1 or tenors.size == 0 or tenors.size != rates.size:
            raise ValueError("tenors and zero_rates must be non-empty 1D arrays of equal length.")
        if np.any(tenors <= 0.0) or np.any(np.diff(tenors) <= 0.0):
            raise ValueError("tenors must be strictly positive and strictly increasing.")
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "zero_rates", rates)

    def zero_rate(self, t: ArrayLike) -> ArrayLike:
        """Interpolate zero rate at maturity t (years), with flat extrapolation."""
        t_arr = np.asarray(t, dtype=np.float64)
        rates = np.interp(t_arr, self.tenors, self.zero_rates)
        return float(rates) if np.ndim(t) == 0 else rates

    def discount_factor(self, t: ArrayLike, spread_bps: float = 0.0) -> ArrayLike:
        """Compute exp(-(r(t) + spread) * t) for time(s) t in years."""
        t_arr = np.asarray(t, dtype=np.float64)
        if np.any(t_arr < 0.0):
            raise ValueError("Time t must be non-negative.")
        spread = spread_bps * 1e-4
        df = np.exp(-(np.interp(t_arr, self.tenors, self.zero_rates) + spread) * t_arr)
        return float(df) if np.ndim(t) == 0 else df


@dataclass(frozen=True)
class BondSpec:
    """Contractual specification of a fixed-rate bullet bond."""

    coupon_rate: float
    maturity_years: float
    face_value: float = 100.0
    frequency: int = 2

    def __post_init__(self) -> None:
        if self.maturity_years <= 0.0:
            raise ValueError("maturity_years must be positive.")
        if self.face_value <= 0.0:
            raise ValueError("face_value must be positive.")
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError("frequency must be one of {1, 2, 4, 12}.")
        if self.coupon_rate < 0.0:
            raise ValueError("coupon_rate must be non-negative.")


@dataclass(frozen=True)
class BondSensitivities:
    """Analytical fixed-income price and interest-rate risk sensitivities."""

    price: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    dv01: float
    convexity: float


def generate_cash_flows(bond: BondSpec) -> tuple[np.ndarray, np.ndarray]:
    """Generate (payment_times_years, cash_flows) for a fixed-rate bullet bond."""
    dt = 1.0 / bond.frequency
    n_periods = int(np.ceil(bond.maturity_years * bond.frequency - 1e-9))
    times = np.array(
        [bond.maturity_years - k * dt for k in range(n_periods - 1, -1, -1)],
        dtype=np.float64,
    )
    times = times[times > 1e-9]
    coupon_cf = bond.face_value * bond.coupon_rate / bond.frequency
    cash_flows = np.full(times.size, coupon_cf, dtype=np.float64)
    cash_flows[-1] += bond.face_value
    return times, cash_flows


def price_from_ytm(bond: BondSpec, ytm: float) -> float:
    """Compute bond present value given annualized yield-to-maturity (compounded at bond frequency)."""
    if ytm <= -float(bond.frequency):
        raise ValueError(f"ytm must be greater than -{bond.frequency}.")
    times, cash_flows = generate_cash_flows(bond)
    discount_factors = (1.0 + ytm / bond.frequency) ** (-bond.frequency * times)
    return float(np.dot(cash_flows, discount_factors))


def price_from_curve(bond: BondSpec, curve: YieldCurve, spread_bps: float = 0.0) -> float:
    """Compute bond present value by discounting cash flows on a zero curve plus Z-spread (bps)."""
    times, cash_flows = generate_cash_flows(bond)
    discount_factors = curve.discount_factor(times, spread_bps=spread_bps)
    return float(np.dot(cash_flows, discount_factors))


def ytm_from_price(
    bond: BondSpec,
    price: float,
    ytm_bounds: tuple[float, float] = (-0.50, 2.00),
) -> float:
    """Solve for annualized yield-to-maturity from bond price using Brent's method."""
    if price <= 0.0:
        raise ValueError("price must be strictly positive.")
    lo, hi = ytm_bounds
    f_lo = price_from_ytm(bond, lo) - price
    f_hi = price_from_ytm(bond, hi) - price
    if f_lo * f_hi > 0.0:
        raise ValueError(f"Price {price:.4f} not bracketed within YTM bounds {ytm_bounds}.")
    return float(brentq(lambda y: price_from_ytm(bond, y) - price, lo, hi, xtol=1e-10))


def z_spread_from_price(
    bond: BondSpec,
    curve: YieldCurve,
    price: float,
    spread_bounds_bps: tuple[float, float] = (-1000.0, 10000.0),
) -> float:
    """Solve for constant Z-spread (in bps) over the zero curve matching the given price."""
    if price <= 0.0:
        raise ValueError("price must be strictly positive.")
    lo, hi = spread_bounds_bps
    f_lo = price_from_curve(bond, curve, lo) - price
    f_hi = price_from_curve(bond, curve, hi) - price
    if f_lo * f_hi > 0.0:
        raise ValueError(
            f"Price {price:.4f} not bracketed within Z-spread bounds {spread_bounds_bps} bps."
        )
    return float(brentq(lambda s: price_from_curve(bond, curve, s) - price, lo, hi, xtol=1e-8))


def compute_sensitivities(bond: BondSpec, ytm: float) -> BondSensitivities:
    """Compute analytical price, Macaulay/modified duration, DV01, and convexity at given YTM."""
    if ytm <= -float(bond.frequency):
        raise ValueError(f"ytm must be greater than -{bond.frequency}.")
    times, cash_flows = generate_cash_flows(bond)
    comp = 1.0 + ytm / bond.frequency
    pv_factors = comp ** (-bond.frequency * times)
    pv_cfs = cash_flows * pv_factors
    price = float(np.sum(pv_cfs))

    macaulay_dur = float(np.sum(times * pv_cfs) / price)
    modified_dur = macaulay_dur / comp
    dv01 = modified_dur * price * 1e-4
    convexity = float(np.sum(times * (times + 1.0 / bond.frequency) * pv_cfs) / (price * comp**2))

    return BondSensitivities(
        price=price,
        ytm=float(ytm),
        macaulay_duration=macaulay_dur,
        modified_duration=modified_dur,
        dv01=dv01,
        convexity=convexity,
    )
