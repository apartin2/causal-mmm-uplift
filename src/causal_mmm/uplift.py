"""T-Learner & X-Learner CATE uplift estimators and Qini/AUUC evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression


class TLearnerUplift:
    """Two-model T-Learner estimating CATE(x) = E[Y|T=1,X=x] - E[Y|T=0,X=x]."""

    def __init__(self, random_state: int = 42) -> None:
        self.mu0 = HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=random_state)
        self.mu1 = HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=random_state)

    def fit(self, X: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> "TLearnerUplift":
        t = np.asarray(treatment, dtype=int)
        self.mu0.fit(X[t == 0], y[t == 0])
        self.mu1.fit(X[t == 1], y[t == 1])
        return self

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        return self.mu1.predict(X) - self.mu0.predict(X)

    def predict_treated_propensity(self, X: np.ndarray) -> np.ndarray:
        return self.mu1.predict(X)


class XLearnerUplift:
    """X-Learner (Kunzel et al.) combining imputed treatment residuals with propensity weighting."""

    def __init__(self, random_state: int = 42) -> None:
        self.mu0 = HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=random_state)
        self.mu1 = HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=random_state)
        self.tau0 = HistGradientBoostingRegressor(max_depth=4, max_iter=100, random_state=random_state)
        self.tau1 = HistGradientBoostingRegressor(max_depth=4, max_iter=100, random_state=random_state)
        self.propensity = LogisticRegression(max_iter=500, random_state=random_state)

    def fit(self, X: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> "XLearnerUplift":
        t = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        self.mu0.fit(X[t == 0], y_arr[t == 0])
        self.mu1.fit(X[t == 1], y_arr[t == 1])
        self.propensity.fit(X, t)

        d1 = y_arr[t == 1] - self.mu0.predict(X[t == 1])
        d0 = self.mu1.predict(X[t == 0]) - y_arr[t == 0]
        self.tau1.fit(X[t == 1], d1)
        self.tau0.fit(X[t == 0], d0)
        return self

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        g = np.clip(self.propensity.predict_proba(X)[:, 1], 0.05, 0.95)
        return g * self.tau0.predict(X) + (1.0 - g) * self.tau1.predict(X)


def auuc_and_qini(y: np.ndarray, treatment: np.ndarray, scores: np.ndarray, top_frac: float = 0.20) -> dict[str, float]:
    """Compute Qini coefficient and Top-K% incremental lift for an arbitrary targeting score."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    order = np.argsort(-np.asarray(scores, dtype=float))

    y_ord = y_arr[order]
    t_ord = t_arr[order]
    n = len(y_ord)

    cum_t = np.cumsum(t_ord)
    cum_c = np.cumsum(1 - t_ord)
    cum_yt = np.cumsum(y_ord * t_ord)
    cum_yc = np.cumsum(y_ord * (1 - t_ord))

    # Qini curve: Y_T(k) - Y_C(k) * (N_T(k) / N_C(k))
    ratio = np.where(cum_c > 0, cum_t / np.maximum(cum_c, 1), 0.0)
    qini_curve = cum_yt - cum_yc * ratio
    total_nt = max(1, int(np.sum(t_arr)))
    total_nc = max(1, n - total_nt)
    overall_inc = float(np.sum(y_arr[t_arr == 1]) - np.sum(y_arr[t_arr == 0]) * (total_nt / total_nc))
    random_curve = np.linspace(0.0, overall_inc, n)
    qini_coeff = float(np.sum(qini_curve - random_curve) / n)

    k = max(1, int(round(top_frac * n)))
    top_t = y_ord[:k][t_ord[:k] == 1]
    top_c = y_ord[:k][t_ord[:k] == 0]
    top_lift = float(np.mean(top_t) - np.mean(top_c)) if len(top_t) > 0 and len(top_c) > 0 else 0.0
    overall_ate = float(np.mean(y_arr[t_arr == 1]) - np.mean(y_arr[t_arr == 0]))

    return {
        "qini_coeff": round(qini_coeff, 2),
        "top20_uplift": round(top_lift, 4),
        "overall_ate": round(overall_ate, 4),
    }


def generate_uplift_dataset(n: int = 12000, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Generate customer campaign data with Persuadables, Sure Things, Lost Causes, and Sleeping Dogs."""
    rng = np.random.default_rng(seed)
    recency_days = rng.uniform(1, 180, n)
    hist_spend = rng.lognormal(mean=4.2, sigma=0.7, size=n)
    engagement = rng.uniform(0.0, 1.0, n)
    promo_sensitivity = rng.normal(0.0, 1.0, n)

    # Propensity to buy organically: Sure Things have high hist_spend / engagement and low recency (p_control > 0.65)
    base_logit = 0.012 * np.clip(hist_spend, 0, 300) - 0.018 * recency_days + 1.2 * engagement - 0.2
    p_control = 1.0 / (1.0 + np.exp(-base_logit))

    # True treatment effect: Persuadables (promo_sensitivity > 0 and moderate organic propensity) respond strongly,
    # while Sure Things (p_control >= 0.60) have ~0 incremental lift, and Sleeping Dogs have negative lift.
    persuadable = (
        0.26
        * (1.0 / (1.0 + np.exp(-2.5 * promo_sensitivity)))
        * (p_control < 0.55)
        * (p_control > 0.10)
    )
    sleeping_dog = -0.08 * (recency_days > 135) * (engagement < 0.35)
    true_cate = persuadable + sleeping_dog
    p_treat = np.clip(p_control + true_cate, 0.01, 0.99)

    treatment = rng.binomial(1, 0.5, size=n)
    prob = np.where(treatment == 1, p_treat, p_control)
    y = rng.binomial(1, prob).astype(float)

    X_df = pd.DataFrame(
        {
            "recency_days": np.round(recency_days, 2),
            "hist_spend": np.round(hist_spend, 2),
            "engagement": np.round(engagement, 4),
            "promo_sensitivity": np.round(promo_sensitivity, 4),
        }
    )
    return X_df, treatment, y, true_cate
