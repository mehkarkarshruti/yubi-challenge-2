"""Distribution-free conformal uncertainty calibrators: SCP, CQR, and Mondrian."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from src.valuation_model import HybridValuationModel

DEFAULT_ALPHAS: tuple[float, ...] = (0.10, 0.05)


@dataclass(frozen=True)
class ConformalIntervals:
    """Calibrated prediction intervals and point estimates."""

    lower: np.ndarray
    upper: np.ndarray
    point: np.ndarray
    alpha: float

    @property
    def coverage_target(self) -> float:
        """Nominal coverage level (1 - alpha)."""
        return 1.0 - self.alpha

    @property
    def widths(self) -> np.ndarray:
        """Interval widths (upper - lower)."""
        return self.upper - self.lower


def _sanitize_array(arr: np.ndarray, *, fallback: float = 0.0) -> np.ndarray:
    """Convert array to finite 1D float64."""
    out = np.asarray(arr, dtype=np.float64).reshape(-1)
    return np.nan_to_num(out, nan=fallback, posinf=1e6, neginf=-1e6)


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute finite-sample adjusted conformal quantile ceil((n + 1) * (1 - alpha)) / n."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha}.")
    clean = _sanitize_array(scores)
    n = clean.size
    if n == 0:
        raise ValueError("Calibration scores must not be empty.")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(np.inf)
    idx = max(k - 1, 0)
    sorted_scores = np.sort(clean)
    return float(sorted_scores[idx])


def _finalize_bounds(
    lower: np.ndarray,
    upper: np.ndarray,
    point: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure non-negative, non-crossing bounds while preserving +inf upper bounds."""
    pt = np.clip(_sanitize_array(point, fallback=100.0), 0.0, 1e6)
    lo = np.clip(_sanitize_array(lower, fallback=0.0), 0.0, 1e6)

    hi_raw = np.asarray(upper, dtype=np.float64).reshape(-1)
    hi = np.where(np.isnan(hi_raw), 100.0, hi_raw)
    hi = np.where(np.isneginf(hi), 0.0, hi)
    hi = np.where(np.isposinf(hi), np.inf, np.clip(hi, 0.0, 1e6))

    # Guard against inverted finite bounds (possible when CQR q_alpha < 0 and raw quantiles are close)
    inverted = lo > hi
    if np.any(inverted):
        mid = 0.5 * (lo + np.where(np.isposinf(hi), lo, hi))
        lo = np.where(inverted, mid, lo)
        hi = np.where(inverted, mid, hi)
    return lo, hi, pt


def evaluate_intervals(
    y_true: np.ndarray,
    intervals: ConformalIntervals,
    groups: np.ndarray | None = None,
) -> dict[str, object]:
    """Compute empirical coverage, mean/median width, and optional per-group breakdown."""
    y = _sanitize_array(y_true)
    if y.size != intervals.lower.size:
        raise ValueError("y_true and intervals must have the same length.")

    covered = (y >= intervals.lower) & (y <= intervals.upper)
    widths = intervals.widths
    metrics: dict[str, object] = {
        "coverage": float(np.mean(covered)) if y.size > 0 else 0.0,
        "target_coverage": intervals.coverage_target,
        "mean_width": float(np.mean(widths)) if y.size > 0 else 0.0,
        "median_width": float(np.median(widths)) if y.size > 0 else 0.0,
        "n_samples": int(y.size),
    }

    if groups is not None:
        grp_arr = np.asarray(groups, dtype=object).reshape(-1)
        if grp_arr.size != y.size:
            raise ValueError("groups and y_true must have the same length.")
        per_group: dict[str, dict[str, float | int]] = {}
        for g in np.unique(grp_arr):
            mask = grp_arr == g
            per_group[str(g)] = {
                "coverage": float(np.mean(covered[mask])),
                "mean_width": float(np.mean(widths[mask])),
                "n_samples": int(np.sum(mask)),
            }
        metrics["per_group"] = per_group

    return metrics


@dataclass
class SplitConformalCalibrator:
    """Split Conformal Prediction (SCP) using absolute residual nonconformity scores."""

    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    _scores: np.ndarray | None = field(default=None, init=False, repr=False)
    _quantiles: dict[float, float] = field(default_factory=dict, init=False, repr=False)

    def fit(self, y_cal: np.ndarray, y_pred_cal: np.ndarray) -> SplitConformalCalibrator:
        """Calibrate residual quantiles from calibration targets and point predictions."""
        y = _sanitize_array(y_cal)
        y_hat = _sanitize_array(y_pred_cal)
        if y.size == 0 or y.size != y_hat.size:
            raise ValueError("y_cal and y_pred_cal must be non-empty arrays of equal length.")

        self._scores = np.abs(y - y_hat)
        self._quantiles = {float(a): _conformal_quantile(self._scores, float(a)) for a in self.alphas}
        return self

    def fit_from_model(
        self,
        model: HybridValuationModel,
        cal_df: pd.DataFrame,
        target_col: str = "true_price",
    ) -> SplitConformalCalibrator:
        """Fit SCP directly from a fitted HybridValuationModel and calibration DataFrame."""
        y_cal = cal_df[target_col].to_numpy(dtype=np.float64)
        y_pred_cal = model.predict(cal_df)
        return self.fit(y_cal, y_pred_cal)

    def get_radius(self, alpha: float) -> float:
        """Return calibrated conformal radius for nominal miscoverage alpha."""
        if self._scores is None:
            raise RuntimeError("SplitConformalCalibrator must be fitted before predicting.")
        key = float(alpha)
        if key not in self._quantiles:
            self._quantiles[key] = _conformal_quantile(self._scores, key)
        return self._quantiles[key]

    def predict_intervals(self, y_pred: np.ndarray, alpha: float = 0.10) -> ConformalIntervals:
        """Construct symmetric split conformal intervals around point predictions."""
        radius = self.get_radius(alpha)
        pt = _sanitize_array(y_pred, fallback=100.0)
        lo, hi, pt = _finalize_bounds(pt - radius, pt + radius, pt)
        return ConformalIntervals(lower=lo, upper=hi, point=pt, alpha=float(alpha))


@dataclass
class CQRCalibrator:
    """Conformalized Quantile Regression (CQR) calibrator for heteroscedastic intervals."""

    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    _scores_by_alpha: dict[float, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _adj_by_alpha: dict[float, float] = field(default_factory=dict, init=False, repr=False)

    def fit(
        self,
        y_cal: np.ndarray,
        q_low_cal: np.ndarray,
        q_high_cal: np.ndarray,
        alpha: float = 0.10,
    ) -> CQRCalibrator:
        """Calibrate CQR adjustment for a single nominal miscoverage level alpha."""
        y = _sanitize_array(y_cal)
        q_lo = _sanitize_array(q_low_cal)
        q_hi = _sanitize_array(q_high_cal)
        if y.size == 0 or not (y.size == q_lo.size == q_hi.size):
            raise ValueError("y_cal, q_low_cal, and q_high_cal must be non-empty arrays of equal length.")

        scores = np.maximum(q_lo - y, y - q_hi)
        key = float(alpha)
        self._scores_by_alpha[key] = scores
        self._adj_by_alpha[key] = _conformal_quantile(scores, key)
        return self

    def fit_from_model(
        self,
        model: HybridValuationModel,
        cal_df: pd.DataFrame,
        target_col: str = "true_price",
    ) -> CQRCalibrator:
        """Fit CQR across all configured alphas using a fitted HybridValuationModel."""
        y_cal = cal_df[target_col].to_numpy(dtype=np.float64)
        for alpha in self.alphas:
            q_lo, q_hi = model.predict_interval_bounds(cal_df, alpha=float(alpha))
            self.fit(y_cal, q_lo, q_hi, alpha=float(alpha))
        return self

    def predict_intervals(
        self,
        q_low: np.ndarray,
        q_high: np.ndarray,
        point_pred: np.ndarray | None = None,
        alpha: float = 0.10,
    ) -> ConformalIntervals:
        """Construct conformalized quantile intervals for nominal miscoverage alpha."""
        key = float(alpha)
        if key not in self._adj_by_alpha:
            raise RuntimeError(f"CQRCalibrator is not fitted for alpha={alpha}.")

        adj = self._adj_by_alpha[key]
        q_lo = _sanitize_array(q_low)
        q_hi = _sanitize_array(q_high)
        if q_lo.size != q_hi.size:
            raise ValueError("q_low and q_high must have the same length.")

        pt = 0.5 * (q_lo + q_hi) if point_pred is None else _sanitize_array(point_pred)
        lo, hi, pt = _finalize_bounds(q_lo - adj, q_hi + adj, pt)
        return ConformalIntervals(lower=lo, upper=hi, point=pt, alpha=key)


@dataclass
class MondrianConformalCalibrator:
    """Group-conditional (Mondrian) conformal calibration stratified by liquidity tier."""

    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    mode: Literal["scp", "cqr"] = "scp"
    min_group_size: int = 10
    _global_scores: dict[float, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _group_scores: dict[float, dict[str, np.ndarray]] = field(default_factory=dict, init=False, repr=False)
    _global_q: dict[float, float] = field(default_factory=dict, init=False, repr=False)
    _group_q: dict[float, dict[str, float]] = field(default_factory=dict, init=False, repr=False)

    def fit(
        self,
        y_cal: np.ndarray,
        groups_cal: np.ndarray,
        *,
        y_pred_cal: np.ndarray | None = None,
        q_low_cal: np.ndarray | None = None,
        q_high_cal: np.ndarray | None = None,
        alpha: float | None = None,
    ) -> MondrianConformalCalibrator:
        """Calibrate group-conditional nonconformity quantiles per liquidity tier."""
        y = _sanitize_array(y_cal)
        grp = np.asarray(groups_cal, dtype=object).reshape(-1)
        if y.size == 0 or y.size != grp.size:
            raise ValueError("y_cal and groups_cal must be non-empty arrays of equal length.")

        if self.mode == "scp":
            if y_pred_cal is None:
                raise ValueError("y_pred_cal is required when mode='scp'.")
            y_hat = _sanitize_array(y_pred_cal)
            if y_hat.size != y.size:
                raise ValueError("y_pred_cal must match y_cal length.")
            scores = np.abs(y - y_hat)
            target_alphas = self.alphas if alpha is None else (float(alpha),)
        elif self.mode == "cqr":
            if q_low_cal is None or q_high_cal is None:
                raise ValueError("q_low_cal and q_high_cal are required when mode='cqr'.")
            if alpha is None:
                raise ValueError("alpha must be specified when fitting Mondrian CQR.")
            q_lo = _sanitize_array(q_low_cal)
            q_hi = _sanitize_array(q_high_cal)
            if not (q_lo.size == q_hi.size == y.size):
                raise ValueError("q_low_cal and q_high_cal must match y_cal length.")
            scores = np.maximum(q_lo - y, y - q_hi)
            target_alphas = (float(alpha),)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        for a in target_alphas:
            a_f = float(a)
            self._global_scores[a_f] = scores
            self._global_q[a_f] = _conformal_quantile(scores, a_f)
            grp_scores: dict[str, np.ndarray] = {}
            grp_quantiles: dict[str, float] = {}
            for g in np.unique(grp):
                mask = grp == g
                g_key = str(g)
                g_sc = scores[mask]
                grp_scores[g_key] = g_sc
                if g_sc.size >= self.min_group_size:
                    grp_quantiles[g_key] = _conformal_quantile(g_sc, a_f)
                else:
                    grp_quantiles[g_key] = self._global_q[a_f]
            self._group_scores[a_f] = grp_scores
            self._group_q[a_f] = grp_quantiles

        return self

    def fit_from_model(
        self,
        model: HybridValuationModel,
        cal_df: pd.DataFrame,
        group_col: str = "liquidity_tier",
        target_col: str = "true_price",
    ) -> MondrianConformalCalibrator:
        """Fit Mondrian calibrator directly from a fitted HybridValuationModel."""
        if group_col not in cal_df.columns:
            raise ValueError(f"group_col '{group_col}' not found in cal_df.")
        y_cal = cal_df[target_col].to_numpy(dtype=np.float64)
        groups_cal = cal_df[group_col].astype(str).to_numpy()

        if self.mode == "scp":
            y_pred_cal = model.predict(cal_df)
            return self.fit(y_cal, groups_cal, y_pred_cal=y_pred_cal)

        for alpha in self.alphas:
            q_lo, q_hi = model.predict_interval_bounds(cal_df, alpha=float(alpha))
            self.fit(y_cal, groups_cal, q_low_cal=q_lo, q_high_cal=q_hi, alpha=float(alpha))
        return self

    def _group_adjustments(self, groups: np.ndarray, alpha: float) -> np.ndarray:
        """Look up conformal adjustment/radius for each sample's liquidity tier."""
        a_f = float(alpha)
        if a_f not in self._global_q:
            raise RuntimeError(f"MondrianConformalCalibrator is not fitted for alpha={alpha}.")
        global_q = self._global_q[a_f]
        grp_q = self._group_q[a_f]
        grp_arr = np.asarray(groups, dtype=object).reshape(-1)
        return np.array([grp_q.get(str(g), global_q) for g in grp_arr], dtype=np.float64)

    def predict_intervals(
        self,
        groups: np.ndarray,
        *,
        y_pred: np.ndarray | None = None,
        q_low: np.ndarray | None = None,
        q_high: np.ndarray | None = None,
        alpha: float = 0.10,
    ) -> ConformalIntervals:
        """Construct group-conditional prediction intervals for each sample."""
        adj = self._group_adjustments(groups, alpha)

        if self.mode == "scp":
            if y_pred is None:
                raise ValueError("y_pred is required when mode='scp'.")
            pt = _sanitize_array(y_pred, fallback=100.0)
            if pt.size != adj.size:
                raise ValueError("y_pred and groups must have the same length.")
            lo, hi, pt = _finalize_bounds(pt - adj, pt + adj, pt)
            return ConformalIntervals(lower=lo, upper=hi, point=pt, alpha=float(alpha))

        if q_low is None or q_high is None:
            raise ValueError("q_low and q_high are required when mode='cqr'.")
        q_lo = _sanitize_array(q_low)
        q_hi = _sanitize_array(q_high)
        if not (q_lo.size == q_hi.size == adj.size):
            raise ValueError("q_low, q_high, and groups must have the same length.")
        pt = 0.5 * (q_lo + q_hi) if y_pred is None else _sanitize_array(y_pred)
        lo, hi, pt = _finalize_bounds(q_lo - adj, q_hi + adj, pt)
        return ConformalIntervals(lower=lo, upper=hi, point=pt, alpha=float(alpha))
