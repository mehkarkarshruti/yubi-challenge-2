"""Hybrid fixed-income valuation engine: analytical baseline + gradient-boosted residual & quantile models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder

from src.fixed_income_math import YieldCurve
from src.synthetic_market import RATING_BASE_SPREADS_BPS, default_yield_curve

DEFAULT_QUANTILES: tuple[float, ...] = (0.025, 0.05, 0.95, 0.975)


@dataclass
class HybridValuationModel:
    """Analytical curve + rating-spread baseline combined with HistGBT residual & quantile learners."""

    curve: YieldCurve = field(default_factory=default_yield_curve)
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    max_iter: int = 150
    learning_rate: float = 0.07
    max_depth: int = 6
    min_samples_leaf: int = 20
    l2_regularization: float = 0.1
    random_state: int = 42
    use_observed_price: bool = True

    def __post_init__(self) -> None:
        sorted_q = tuple(sorted(set(float(q) for q in self.quantiles)))
        for q in sorted_q:
            if not (0.0 < q < 1.0):
                raise ValueError(f"Quantiles must be strictly in (0, 1), got {q}.")
        self.quantiles = sorted_q
        self._encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.float64,
        )
        self._point_model: HistGradientBoostingRegressor | None = None
        self._quantile_models: dict[float, HistGradientBoostingRegressor] = {}
        self._is_fitted: bool = False

    def predict_baseline(self, df: pd.DataFrame, curve: YieldCurve | None = None) -> np.ndarray:
        """Compute vectorized analytical curve + rating-spread baseline fair value for each bond."""
        n = len(df)
        if n == 0:
            return np.empty(0, dtype=np.float64)

        active_curve = curve if curve is not None else self.curve

        coupons = np.nan_to_num(df["coupon_rate"].to_numpy(dtype=np.float64), nan=0.05, posinf=0.20, neginf=0.0)
        coupons = np.clip(coupons, 0.0, 0.25)

        maturities = np.nan_to_num(
            df["maturity_years"].to_numpy(dtype=np.float64), nan=5.0, posinf=30.0, neginf=0.1
        )
        maturities = np.clip(maturities, 0.05, 50.0)

        ratings = df["credit_rating"].astype(str).to_numpy()
        spreads = np.array([RATING_BASE_SPREADS_BPS.get(r, 200.0) for r in ratings], dtype=np.float64) * 1e-4

        freq = 2
        dt = 1.0 / freq
        face = 100.0
        n_periods = np.ceil(maturities * freq - 1e-9).astype(np.int64)
        max_periods = int(np.max(n_periods))

        # Payment times t_{i, k} = T_i - (n_periods_i - 1 - k) * dt for k in 0..max_periods-1
        k_idx = np.arange(max_periods, dtype=np.float64)[None, :]
        # Shift so active payments are at the end: valid when k >= max_periods - n_periods
        offset = (max_periods - 1) - k_idx
        times = maturities[:, None] - offset * dt
        valid = times > 1e-9

        safe_times = np.where(valid, times, 0.0)
        zero_rates = np.interp(safe_times, active_curve.tenors, active_curve.zero_rates)
        dfs = np.where(valid, np.exp(-(zero_rates + spreads[:, None]) * safe_times), 0.0)

        coupon_cf = (face * coupons / freq)[:, None]
        cash_flows = np.where(valid, coupon_cf, 0.0)
        cash_flows[:, -1] += face

        baseline = np.sum(cash_flows * dfs, axis=1)
        baseline = np.clip(baseline, 1.0, 300.0)
        return np.nan_to_num(baseline, nan=100.0, posinf=300.0, neginf=1.0)

    def _build_features(
        self,
        df: pd.DataFrame,
        baseline: np.ndarray,
        *,
        fit_encoder: bool,
        curve: YieldCurve | None = None,
    ) -> np.ndarray:
        """Construct sanitized numeric + encoded categorical feature matrix."""
        n = len(df)
        n_numeric = 11 if self.use_observed_price else 9
        if n == 0:
            return np.empty((0, n_numeric + 2), dtype=np.float64)
        active_curve = curve if curve is not None else self.curve

        coupon = np.clip(
            np.nan_to_num(df["coupon_rate"].to_numpy(dtype=np.float64), nan=0.05, posinf=0.25, neginf=0.0),
            0.0,
            0.25,
        )
        maturity = np.clip(
            np.nan_to_num(df["maturity_years"].to_numpy(dtype=np.float64), nan=5.0, posinf=50.0, neginf=0.05),
            0.05,
            50.0,
        )
        issue_size = np.clip(
            np.nan_to_num(df["issue_size_mm"].to_numpy(dtype=np.float64), nan=250.0, posinf=10000.0, neginf=1.0),
            1.0,
            10000.0,
        )
        days_stale = np.clip(
            np.nan_to_num(
                df["days_since_last_trade"].to_numpy(dtype=np.float64), nan=30.0, posinf=2000.0, neginf=0.0
            ),
            0.0,
            2000.0,
        )
        bid_ask = np.clip(
            np.nan_to_num(
                df["bid_ask_spread_bps"].to_numpy(dtype=np.float64), nan=50.0, posinf=5000.0, neginf=0.0
            ),
            0.0,
            5000.0,
        )

        if "observed_price" in df.columns:
            obs_px = np.clip(
                np.nan_to_num(
                    df["observed_price"].to_numpy(dtype=np.float64),
                    nan=100.0,
                    posinf=300.0,
                    neginf=1.0,
                ),
                1.0,
                300.0,
            )
        else:
            obs_px = baseline.copy()

        curve_rate = np.asarray(active_curve.zero_rate(maturity), dtype=np.float64)
        ratings = df["credit_rating"].astype(str).to_numpy()
        rating_spread = np.array([RATING_BASE_SPREADS_BPS.get(r, 200.0) for r in ratings], dtype=np.float64)

        cat_df = df[["credit_rating", "sector"]].astype(str)
        if fit_encoder:
            cat_encoded = self._encoder.fit_transform(cat_df)
        else:
            cat_encoded = self._encoder.transform(cat_df)

        numeric_cols = [
            coupon,
            maturity,
            np.log1p(issue_size),
            days_stale,
            np.log1p(days_stale),
            bid_ask,
        ]
        if self.use_observed_price:
            numeric_cols.extend([obs_px, obs_px - baseline])
        numeric_cols.extend([baseline, curve_rate, rating_spread])

        numeric = np.column_stack(numeric_cols)
        features = np.hstack([numeric, cat_encoded])
        return np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)

    def fit(self, train_df: pd.DataFrame, target_col: str = "true_price") -> HybridValuationModel:
        """Fit residual point regressor and quantile regressors on training data."""
        if len(train_df) == 0:
            raise ValueError("train_df must not be empty.")
        if target_col not in train_df.columns:
            raise ValueError(f"target_col '{target_col}' not found in train_df.")

        y_true = np.nan_to_num(train_df[target_col].to_numpy(dtype=np.float64), nan=100.0, posinf=300.0, neginf=1.0)
        baseline = self.predict_baseline(train_df)
        residuals = y_true - baseline

        X = self._build_features(train_df, baseline, fit_encoder=True)
        cat_indices = [X.shape[1] - 2, X.shape[1] - 1]

        common_params = dict(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=min(self.min_samples_leaf, max(1, len(train_df) // 5)),
            l2_regularization=self.l2_regularization,
            categorical_features=cat_indices,
            random_state=self.random_state,
        )

        self._point_model = HistGradientBoostingRegressor(loss="squared_error", **common_params)
        self._point_model.fit(X, residuals)

        self._quantile_models = {}
        for q in self.quantiles:
            q_model = HistGradientBoostingRegressor(loss="quantile", quantile=q, **common_params)
            q_model.fit(X, residuals)
            self._quantile_models[q] = q_model

        self._is_fitted = True
        return self

    def _require_fitted(self) -> None:
        if not self._is_fitted or self._point_model is None:
            raise RuntimeError("HybridValuationModel must be fitted before calling predict.")

    def predict(self, df: pd.DataFrame, curve: YieldCurve | None = None) -> np.ndarray:
        """Predict fair-value bond prices combining analytical baseline and learned residuals."""
        self._require_fitted()
        assert self._point_model is not None
        if len(df) == 0:
            return np.empty(0, dtype=np.float64)

        baseline = self.predict_baseline(df, curve=curve)
        X = self._build_features(df, baseline, fit_encoder=False, curve=curve)
        pred_residual = self._point_model.predict(X)
        preds = np.clip(baseline + pred_residual, 1.0, 300.0)
        return np.nan_to_num(preds, nan=100.0, posinf=300.0, neginf=1.0)

    def predict_quantiles(
        self,
        df: pd.DataFrame,
        quantiles: Iterable[float] | None = None,
        curve: YieldCurve | None = None,
    ) -> dict[float, np.ndarray]:
        """Predict monotonic fair-value quantiles for the requested quantile levels."""
        self._require_fitted()
        req_q = tuple(sorted(self.quantiles if quantiles is None else (float(q) for q in quantiles)))
        for q in req_q:
            if q not in self._quantile_models:
                raise KeyError(f"Quantile {q} was not fitted. Available: {self.quantiles}.")

        if len(df) == 0:
            return {q: np.empty(0, dtype=np.float64) for q in req_q}

        baseline = self.predict_baseline(df, curve=curve)
        X = self._build_features(df, baseline, fit_encoder=False, curve=curve)

        raw_matrix = np.column_stack(
            [np.clip(baseline + self._quantile_models[q].predict(X), 1.0, 300.0) for q in req_q]
        )
        raw_matrix = np.nan_to_num(raw_matrix, nan=100.0, posinf=300.0, neginf=1.0)
        # Enforce non-crossing quantiles across columns
        mono_matrix = np.maximum.accumulate(raw_matrix, axis=1)

        return {q: mono_matrix[:, idx].copy() for idx, q in enumerate(req_q)}

    def predict_interval_bounds(
        self,
        df: pd.DataFrame,
        alpha: float = 0.10,
        curve: YieldCurve | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return raw (lower, upper) quantile predictions for nominal miscoverage alpha."""
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be strictly in (0, 1).")
        q_low = round(alpha / 2.0, 6)
        q_high = round(1.0 - alpha / 2.0, 6)
        preds = self.predict_quantiles(df, quantiles=(q_low, q_high), curve=curve)
        return preds[q_low], preds[q_high]
