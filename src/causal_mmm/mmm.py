"""Regularized non-negative MMM with PIT guards, Laplace uncertainty, and rolling backtests."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_percentage_error, r2_score, root_mean_squared_error

from .adstock import geometric_adstock, hill_saturation


@dataclass(frozen=True)
class ChannelSpec:
    """Carryover and saturation shape parameters per media channel."""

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


def _validate_chronological(df: pd.DataFrame, date_col: str | None) -> None:
    """Ensure rows are strictly ordered in time with no duplicate timestamps."""
    if not date_col or date_col not in df.columns:
        return
    dates = pd.to_datetime(df[date_col])
    if dates.isna().any():
        raise ValueError(f"PIT violation: NaT values found in '{date_col}'")
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError(f"PIT violation: '{date_col}' must be strictly increasing and unique")


def _validate_pit_boundary(history_df: pd.DataFrame, df: pd.DataFrame, date_col: str | None) -> None:
    """Ensure history_df strictly precedes df so no future rows leak into adstock."""
    _validate_chronological(history_df, date_col)
    _validate_chronological(df, date_col)
    if date_col and date_col in history_df.columns and date_col in df.columns:
        hist_max = pd.to_datetime(history_df[date_col]).max()
        eval_min = pd.to_datetime(df[date_col]).min()
        if hist_max >= eval_min:
            raise ValueError(
                f"PIT leakage: history_df max ({hist_max}) >= evaluation min ({eval_min})"
            )


class BayesianRidgeMMM:
    """Non-negative MAP Marketing Mix Model with Gaussian prior & Laplace uncertainty."""

    def __init__(self, channels: list[ChannelSpec], prior_std: float | None = None) -> None:
        self.channels = channels
        self.prior_std = prior_std
        self.effective_prior_std_: float = 50000.0
        self.channel_betas_: np.ndarray | None = None
        self.channel_stds_: np.ndarray | None = None
        self.control_weights_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None
        self.theta_cov_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.noise_std_: float = 1.0
        self.train_end_date_: pd.Timestamp | None = None
        self._control_cols: list[str] = []

    def _transform_media(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for spec in self.channels:
            ad = geometric_adstock(df[spec.name].to_numpy(dtype=float), spec.decay)
            sat = hill_saturation(ad, spec.half_saturation, spec.slope)
            cols.append(sat)
        return np.column_stack(cols) if cols else np.empty((len(df), 0))

    def _build_design(self, df: pd.DataFrame, history_df: pd.DataFrame | None = None) -> np.ndarray:
        if history_df is not None and len(history_df) > 0:
            combined = pd.concat([history_df, df], ignore_index=True)
            X_media = self._transform_media(combined)[len(history_df) :]
        else:
            X_media = self._transform_media(df)
        X_ctrl = df[self._control_cols].to_numpy(dtype=float) if self._control_cols else np.empty((len(df), 0))
        return np.column_stack([np.ones(len(df)), X_media, X_ctrl])

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "revenue",
        control_cols: list[str] | None = None,
        date_col: str | None = "week",
    ) -> "BayesianRidgeMMM":
        _validate_chronological(df, date_col)
        if date_col and date_col in df.columns and len(df) > 0:
            self.train_end_date_ = pd.to_datetime(df[date_col]).max()

        self._control_cols = control_cols or []
        X_full = self._build_design(df)
        y = df[target_col].to_numpy(dtype=float)

        n_media = len(self.channels)
        n_ctrl = len(self._control_cols)

        eff_prior_std = self.prior_std if self.prior_std is not None else max(2.0 * float(np.std(y)), 1.0)
        self.effective_prior_std_ = eff_prior_std

        prior_prec = np.zeros(X_full.shape[1])
        prior_prec[1 : 1 + n_media] = 1.0 / (eff_prior_std ** 2)
        if n_ctrl > 0:
            prior_prec[1 + n_media :] = 1.0 / (eff_prior_std ** 2)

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

        hessian = (X_full.T @ X_full) / max(sigma2, 1e-6) + np.diag(prior_prec)
        cov = np.linalg.pinv(hessian)
        stds = np.sqrt(np.maximum(np.diag(cov), 1e-9))

        self.theta_ = theta
        self.theta_cov_ = cov
        self.intercept_ = float(theta[0])
        self.channel_betas_ = theta[1 : 1 + n_media]
        self.channel_stds_ = stds[1 : 1 + n_media]
        self.control_weights_ = theta[1 + n_media :] if n_ctrl > 0 else np.empty(0)
        return self

    def predict_with_interval(
        self,
        df: pd.DataFrame,
        history_df: pd.DataFrame | None = None,
        date_col: str | None = "week",
        z: float = 1.645,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return PIT predictions and 90% predictive intervals (epistemic + aleatoric)."""
        if self.theta_ is None or self.theta_cov_ is None:
            raise RuntimeError("Model must be fit before predict()")
        if history_df is not None and len(history_df) > 0:
            _validate_pit_boundary(history_df, df, date_col)
        else:
            _validate_chronological(df, date_col)

        X_full = self._build_design(df, history_df=history_df)
        y_pred = X_full @ self.theta_
        epistemic_var = np.einsum("ij,jk,ik->i", X_full, self.theta_cov_, X_full)
        pred_std = np.sqrt(np.maximum((self.noise_std_ ** 2) + epistemic_var, 1e-9))
        return y_pred, y_pred - z * pred_std, y_pred + z * pred_std

    def predict(
        self,
        df: pd.DataFrame,
        history_df: pd.DataFrame | None = None,
        date_col: str | None = "week",
    ) -> np.ndarray:
        y_pred, _, _ = self.predict_with_interval(df, history_df=history_df, date_col=date_col)
        return y_pred

    def evaluate(
        self,
        df: pd.DataFrame,
        target_col: str = "revenue",
        history_df: pd.DataFrame | None = None,
        date_col: str | None = "week",
    ) -> dict[str, float]:
        y_true = df[target_col].to_numpy(dtype=float)
        y_pred, y_low, y_high = self.predict_with_interval(df, history_df=history_df, date_col=date_col)
        coverage_90 = float(np.mean((y_true >= y_low) & (y_true <= y_high)))
        return {
            "r2": round(float(r2_score(y_true, y_pred)), 4),
            "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
            "mape": round(float(mean_absolute_percentage_error(y_true, y_pred)), 4),
            "coverage_90": round(coverage_90, 3),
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


def select_channel_specs_in_fold(
    train_df: pd.DataFrame,
    channel_names: list[str],
    target_col: str = "revenue",
    control_cols: list[str] | None = None,
    date_col: str | None = "week",
    decay_grid: tuple[float, ...] = (0.25, 0.50, 0.70),
    sat_multipliers: tuple[float, ...] = (0.65, 1.0, 1.35),
) -> list[ChannelSpec]:
    """Select adstock decay & saturation half-point strictly inside `train_df` (zero test leakage)."""
    _validate_chronological(train_df, date_col)
    split = max(24, int(round(0.75 * len(train_df))))
    inner_train = train_df.iloc[:split]
    inner_val = train_df.iloc[split:]

    # Build candidate specs per channel using only inner_train spend scale
    candidates_per_ch: list[list[ChannelSpec]] = []
    for ch in channel_names:
        ch_cands: list[ChannelSpec] = []
        spend_arr = inner_train[ch].to_numpy(dtype=float)
        for d in decay_grid:
            med_ad = float(np.median(geometric_adstock(spend_arr, d)))
            for m in sat_multipliers:
                ch_cands.append(ChannelSpec(ch, decay=d, half_saturation=max(1e-4, round(med_ad * m, 4)), slope=1.5))
        candidates_per_ch.append(ch_cands)

    # Coordinate search (1 pass per channel) from median candidate to avoid combinatorial explosion
    selected = [cands[len(cands) // 2] for cands in candidates_per_ch]
    for idx, ch_cands in enumerate(candidates_per_ch):
        best_rmse = float("inf")
        best_spec = selected[idx]
        for cand in ch_cands:
            trial = list(selected)
            trial[idx] = cand
            model = BayesianRidgeMMM(trial).fit(
                inner_train, target_col=target_col, control_cols=control_cols, date_col=date_col
            )
            rmse = model.evaluate(inner_val, target_col=target_col, history_df=inner_train, date_col=date_col)["rmse"]
            if rmse < best_rmse:
                best_rmse = rmse
                best_spec = cand
        selected[idx] = best_spec
    return selected


def rolling_pit_backtest(
    df: pd.DataFrame,
    channel_names: list[str],
    control_cols: list[str],
    target_col: str = "revenue",
    date_col: str | None = "week",
    cutoffs: tuple[int, ...] = (84, 102, 120, 138),
    horizon: int = 18,
) -> dict:
    """Expanding-window PIT backtest comparing in-fold MMM vs. controls-only baseline."""
    _validate_chronological(df, date_col)
    folds: list[dict] = []
    for c in cutoffs:
        if c + horizon > len(df):
            continue
        train_df = df.iloc[:c]
        test_df = df.iloc[c : c + horizon]

        in_fold_specs = select_channel_specs_in_fold(
            train_df, channel_names, target_col=target_col, control_cols=control_cols, date_col=date_col
        )
        mmm = BayesianRidgeMMM(in_fold_specs).fit(
            train_df, target_col=target_col, control_cols=control_cols, date_col=date_col
        )
        mmm_eval = mmm.evaluate(test_df, target_col=target_col, history_df=train_df, date_col=date_col)

        ctrl_only = BayesianRidgeMMM([]).fit(
            train_df, target_col=target_col, control_cols=control_cols, date_col=date_col
        )
        ctrl_eval = ctrl_only.evaluate(test_df, target_col=target_col, history_df=train_df, date_col=date_col)

        folds.append(
            {
                "cutoff_week": c,
                "horizon": horizon,
                "mmm_r2": mmm_eval["r2"],
                "mmm_rmse": mmm_eval["rmse"],
                "mmm_mape": mmm_eval["mape"],
                "mmm_coverage_90": mmm_eval["coverage_90"],
                "controls_rmse": ctrl_eval["rmse"],
                "rmse_reduction_pct": round((ctrl_eval["rmse"] - mmm_eval["rmse"]) / max(ctrl_eval["rmse"], 1e-6) * 100, 2),
            }
        )

    return {
        "n_folds": len(folds),
        "mean_mmm_r2": round(float(np.mean([f["mmm_r2"] for f in folds])), 4),
        "mean_mmm_rmse": round(float(np.mean([f["mmm_rmse"] for f in folds])), 2),
        "mean_controls_rmse": round(float(np.mean([f["controls_rmse"] for f in folds])), 2),
        "mean_rmse_reduction_pct": round(float(np.mean([f["rmse_reduction_pct"] for f in folds])), 2),
        "mean_coverage_90": round(float(np.mean([f["mmm_coverage_90"] for f in folds])), 3),
        "folds": folds,
    }


def generate_mmm_dataset(
    n_weeks: int = 156,
    seed: int = 42,
    noise_std: float = 4500.0,
) -> tuple[pd.DataFrame, list[ChannelSpec], dict[str, float]]:
    """Generate 3 years of weekly multi-channel marketing data with realistic noise."""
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

    rev = rev + rng.normal(0, noise_std, n_weeks)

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
