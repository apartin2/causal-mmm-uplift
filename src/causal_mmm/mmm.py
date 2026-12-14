"""Regularized non-negative MMM with Laplace posterior credible intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_percentage_error, r2_score, root_mean_squared_error

from .adstock import geometric_adstock, hill_saturation


@dataclass(frozen=True)
class ChannelSpec:
    """Known or grid-searched carryover and saturation shape parameters per media channel."""

    name: str
    decay: float
    half_saturation: float
    slope: float = 1.5


@dataclass
class ChannelPosterior:
    """Estimated channel contribution, ROAS, and 90% Laplace credible interval."""

    channel: str
    beta_map: float
    beta_std: float
    total_spend: float
    incremental_revenue: float
    roas_mean: float
    roas_ci90_low: float
    roas_ci90_high: float


class BayesianRidgeMMM:
    """Non-negative MAP Marketing Mix Model with Gaussian prior & Laplace uncertainty."""

    def __init__(self, channels: list[ChannelSpec], prior_std: float = 50000.0) -> None:
        self.channels = channels
        self.prior_std = prior_std
        self.channel_betas_: np.ndarray | None = None
        self.channel_stds_: np.ndarray | None = None
        self.control_weights_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.noise_std_: float = 1.0
        self._control_cols: list[str] = []

    def _transform_media(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for spec in self.channels:
            ad = geometric_adstock(df[spec.name].to_numpy(dtype=float), spec.decay)
            sat = hill_saturation(ad, spec.half_saturation, spec.slope)
            cols.append(sat)
        return np.column_stack(cols)

    def fit(self, df: pd.DataFrame, target_col: str = "revenue", control_cols: list[str] | None = None) -> "BayesianRidgeMMM":
        self._control_cols = control_cols or []
        X_media = self._transform_media(df)
        X_ctrl = df[self._control_cols].to_numpy(dtype=float) if self._control_cols else np.empty((len(df), 0))
        y = df[target_col].to_numpy(dtype=float)

        n_media = X_media.shape[1]
        n_ctrl = X_ctrl.shape[1]
        X_full = np.column_stack([np.ones(len(df)), X_media, X_ctrl])

        # Ridge prior precision on media and controls (unpenalized intercept)
        prior_prec = np.zeros(X_full.shape[1])
        prior_prec[1 : 1 + n_media] = 1.0 / (self.prior_std ** 2)
        if n_ctrl > 0:
            prior_prec[1 + n_media :] = 1.0 / (self.prior_std ** 2)

        def neg_log_post_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            resid = y - X_full @ theta
            loss = 0.5 * float(np.sum(resid ** 2)) + 0.5 * float(np.sum(prior_prec * (theta ** 2)))
            grad = -(X_full.T @ resid) + prior_prec * theta
            return loss, grad

        bounds = [(None, None)] + [(0.0, None)] * n_media + [(None, None)] * n_ctrl
        init = np.zeros(X_full.shape[1])
        init[0] = float(np.mean(y))

        res = minimize(
            neg_log_post_and_grad,
            init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000},
        )
        theta = res.x
        resid = y - X_full @ theta
        dof = max(1, len(df) - X_full.shape[1])
        sigma2 = float(np.sum(resid ** 2) / dof)
        self.noise_std_ = float(np.sqrt(sigma2))

        # Laplace Hessian covariance: (X^T X / sigma^2 + diag(prior_prec))^-1
        hessian = (X_full.T @ X_full) / max(sigma2, 1e-6) + np.diag(prior_prec)
        cov = np.linalg.pinv(hessian)
        stds = np.sqrt(np.maximum(np.diag(cov), 1e-9))

        self.intercept_ = float(theta[0])
        self.channel_betas_ = theta[1 : 1 + n_media]
        self.channel_stds_ = stds[1 : 1 + n_media]
        self.control_weights_ = theta[1 + n_media :] if n_ctrl > 0 else np.empty(0)
        return self

    def predict(self, df: pd.DataFrame, history_df: pd.DataFrame | None = None) -> np.ndarray:
        if self.channel_betas_ is None or self.control_weights_ is None:
            raise RuntimeError("Model must be fit before predict()")
        if history_df is not None and len(history_df) > 0:
            combined = pd.concat([history_df, df], ignore_index=True)
            X_media = self._transform_media(combined)[len(history_df) :]
        else:
            X_media = self._transform_media(df)
        pred = self.intercept_ + X_media @ self.channel_betas_
        if self._control_cols:
            pred = pred + df[self._control_cols].to_numpy(dtype=float) @ self.control_weights_
        return pred

    def evaluate(
        self,
        df: pd.DataFrame,
        target_col: str = "revenue",
        history_df: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        y_true = df[target_col].to_numpy(dtype=float)
        y_pred = self.predict(df, history_df=history_df)
        return {
            "r2": round(float(r2_score(y_true, y_pred)), 4),
            "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
            "mape": round(float(mean_absolute_percentage_error(y_true, y_pred)), 4),
        }

    def channel_posteriors(self, df: pd.DataFrame) -> list[ChannelPosterior]:
        if self.channel_betas_ is None or self.channel_stds_ is None:
            raise RuntimeError("Model must be fit before channel_posteriors()")
        X_media = self._transform_media(df)
        out: list[ChannelPosterior] = []
        for idx, spec in enumerate(self.channels):
            beta = float(self.channel_betas_[idx])
            std = float(self.channel_stds_[idx])
            spend = float(df[spec.name].sum())
            sat_sum = float(X_media[:, idx].sum())
            inc_rev = beta * sat_sum
            roas_mean = inc_rev / max(spend, 1e-6)
            ci_low = max(0.0, (beta - 1.645 * std) * sat_sum / max(spend, 1e-6))
            ci_high = max(ci_low, (beta + 1.645 * std) * sat_sum / max(spend, 1e-6))
            out.append(
                ChannelPosterior(
                    channel=spec.name,
                    beta_map=round(beta, 2),
                    beta_std=round(std, 2),
                    total_spend=round(spend, 2),
                    incremental_revenue=round(inc_rev, 2),
                    roas_mean=round(roas_mean, 3),
                    roas_ci90_low=round(ci_low, 3),
                    roas_ci90_high=round(ci_high, 3),
                )
            )
        return out


def generate_mmm_dataset(n_weeks: int = 156, seed: int = 42) -> tuple[pd.DataFrame, list[ChannelSpec], dict[str, float]]:
    """Generate 3 years of weekly multi-channel marketing data with known ground-truth parameters."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks, dtype=float)

    search_spend = 12000 + 3500 * np.sin(2 * np.pi * t / 52.0) + rng.normal(0, 1200, n_weeks)
    social_spend = 8500 + 2500 * np.cos(2 * np.pi * t / 26.0) + rng.normal(0, 1100, n_weeks)
    display_spend = 5000 + 1800 * rng.uniform(-1, 1, n_weeks) + rng.normal(0, 600, n_weeks)

    search_spend = np.clip(search_spend, 2500, None)
    social_spend = np.clip(social_spend, 1500, None)
    display_spend = np.clip(display_spend, 800, None)

    specs = [
        ChannelSpec("search_spend", decay=0.35, half_saturation=14000.0, slope=1.5),
        ChannelSpec("social_spend", decay=0.55, half_saturation=11000.0, slope=1.4),
        ChannelSpec("display_spend", decay=0.70, half_saturation=9500.0, slope=1.3),
    ]
    true_betas = {"search_spend": 42000.0, "social_spend": 30000.0, "display_spend": 14000.0}

    season_sin = np.sin(2 * np.pi * t / 52.0)
    season_cos = np.cos(2 * np.pi * t / 52.0)
    trend = t / n_weeks

    rev = 85000.0 + 9000.0 * trend + 6500.0 * season_sin - 3200.0 * season_cos
    spends = {"search_spend": search_spend, "social_spend": social_spend, "display_spend": display_spend}
    for spec in specs:
        ad = geometric_adstock(spends[spec.name], spec.decay)
        sat = hill_saturation(ad, spec.half_saturation, spec.slope)
        rev = rev + true_betas[spec.name] * sat

    rev = rev + rng.normal(0, 1800.0, n_weeks)

    df = pd.DataFrame(
        {
            "week": pd.date_range("2023-01-01", periods=n_weeks, freq="W"),
            "search_spend": np.round(search_spend, 2),
            "social_spend": np.round(social_spend, 2),
            "display_spend": np.round(display_spend, 2),
            "trend": trend,
            "season_sin": season_sin,
            "season_cos": season_cos,
            "revenue": np.round(rev, 2),
        }
    )
    return df, specs, true_betas
