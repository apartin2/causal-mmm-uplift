"""Benchmark Naive Propensity vs. T-Learner vs. X-Learner on Hillstrom's 64k email dataset."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from causal_mmm import TLearnerUplift, XLearnerUplift, auuc_and_qini

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "hillstrom.csv"
DATA_URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"


def _evaluate_outcome(df: pd.DataFrame, X: np.ndarray, treatment: np.ndarray, outcome_col: str) -> dict:
    y = df[outcome_col].to_numpy(dtype=float)
    strat_key = treatment * 2 + (y > 0).astype(int)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, test_idx = next(splitter.split(X, strat_key))

    X_tr, t_tr, y_tr = X[train_idx], treatment[train_idx], y[train_idx]
    X_te, t_te, y_te = X[test_idx], treatment[test_idx], y[test_idx]

    t_learner = TLearnerUplift(random_state=42).fit(X_tr, t_tr, y_tr)
    x_learner = XLearnerUplift(random_state=42).fit(X_tr, t_tr, y_tr)

    scores = {
        "naive_propensity": t_learner.predict_treated_propensity(X_te),
        "t_learner": t_learner.predict_uplift(X_te),
        "x_learner": x_learner.predict_uplift(X_te),
    }

    metrics = {name: auuc_and_qini(y_te, t_te, sc, top_frac=0.20) for name, sc in scores.items()}

    # 200-resample paired bootstrap on Qini(X-Learner) - Qini(Naive Propensity)
    rng = np.random.default_rng(42)
    n_te = len(y_te)
    diffs = np.empty(200, dtype=float)
    for b in range(200):
        idx = rng.integers(0, n_te, n_te)
        q_x = auuc_and_qini(y_te[idx], t_te[idx], scores["x_learner"][idx])["qini_coeff"]
        q_n = auuc_and_qini(y_te[idx], t_te[idx], scores["naive_propensity"][idx])["qini_coeff"]
        diffs[b] = q_x - q_n
    bootstrap = {
        "qini_diff_mean": round(float(np.mean(diffs)), 2),
        "qini_diff_ci95_low": round(float(np.percentile(diffs, 2.5)), 2),
        "qini_diff_ci95_high": round(float(np.percentile(diffs, 97.5)), 2),
        "prob_x_gt_naive": round(float(np.mean(diffs > 0)), 3),
    }

    # Decile uplift breakdown for X-Learner vs. Naive Propensity
    deciles = []
    for name in ("naive_propensity", "x_learner"):
        sc = scores[name]
        order = np.argsort(-sc)
        bins = np.array_split(order, 5)  # quintiles (top 20% .. bottom 20%)
        q_lifts = []
        for b in bins:
            yt = y_te[b][t_te[b] == 1]
            yc = y_te[b][t_te[b] == 0]
            lift = float(np.mean(yt) - np.mean(yc)) if len(yt) > 0 and len(yc) > 0 else 0.0
            q_lifts.append(round(lift, 4))
        deciles.append({"method": name, "quintile_lifts_top_to_bottom": q_lifts})

    return {
        "outcome": outcome_col,
        "test_rows": len(test_idx),
        "control_rate": round(float(np.mean(y_te[t_te == 0])), 4),
        "treated_rate": round(float(np.mean(y_te[t_te == 1])), 4),
        "metrics": metrics,
        "paired_bootstrap_x_vs_naive": bootstrap,
        "quintiles": deciles,
    }


def main() -> None:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    # Treatment: any email (Mens or Womens E-Mail) vs. No E-Mail (64,000 customers)
    treatment = (df["segment"] != "No E-Mail").astype(int).to_numpy()

    features = pd.get_dummies(
        df[["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]],
        columns=["zip_code", "channel"],
        drop_first=True,
        dtype=float,
    )
    X = features.to_numpy(dtype=float)

    visit_res = _evaluate_outcome(df, X, treatment, "visit")
    conv_res = _evaluate_outcome(df, X, treatment, "conversion")

    print(
        json.dumps(
            {
                "dataset": "Hillstrom MineThatData (64,000 randomized customers)",
                "feature_count": X.shape[1],
                "visit_outcome": visit_res,
                "conversion_outcome": conv_res,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
