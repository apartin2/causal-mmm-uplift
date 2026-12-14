"""End-to-end benchmark for temporal MMM, budget optimization, and Uplift vs. Propensity."""

from __future__ import annotations

import json

import numpy as np

from causal_mmm import (
    BayesianRidgeMMM,
    TLearnerUplift,
    XLearnerUplift,
    auuc_and_qini,
    generate_mmm_dataset,
    generate_uplift_dataset,
    optimize_budget,
)


def main() -> None:
    # 1. Temporal MMM Backtest (first 120 weeks train, last 36 weeks held-out future)
    df, specs, true_betas = generate_mmm_dataset(n_weeks=156, seed=42)
    train_df = df.iloc[:120].copy()
    test_df = df.iloc[120:].copy()

    controls = ["trend", "season_sin", "season_cos"]
    mmm = BayesianRidgeMMM(specs).fit(train_df, target_col="revenue", control_cols=controls)
    test_metrics = mmm.evaluate(test_df, history_df=train_df)
    posteriors = mmm.channel_posteriors(test_df)

    # 2. Constrained Weekly Budget Optimization at historical mean weekly spend
    hist_weekly_budget = float(df[["search_spend", "social_spend", "display_spend"]].sum(axis=1).mean())
    alloc = optimize_budget(mmm, total_budget=hist_weekly_budget, min_share=0.10, max_share=0.65)

    # 3. Uplift Modeling vs. Naive Propensity Targeting (70/30 split)
    X_df, treatment, y, _ = generate_uplift_dataset(n=12000, seed=42)
    X = X_df.to_numpy()
    split = 8400
    X_tr, t_tr, y_tr = X[:split], treatment[:split], y[:split]
    X_te, t_te, y_te = X[split:], treatment[split:], y[split:]

    t_learner = TLearnerUplift().fit(X_tr, t_tr, y_tr)
    x_learner = XLearnerUplift().fit(X_tr, t_tr, y_tr)

    naive_prop_scores = t_learner.predict_treated_propensity(X_te)
    t_scores = t_learner.predict_uplift(X_te)
    x_scores = x_learner.predict_uplift(X_te)

    uplift_cmp = {
        "naive_propensity": auuc_and_qini(y_te, t_te, naive_prop_scores),
        "t_learner": auuc_and_qini(y_te, t_te, t_scores),
        "x_learner": auuc_and_qini(y_te, t_te, x_scores),
    }

    report = {
        "mmm_test_metrics": test_metrics,
        "true_betas": true_betas,
        "channel_posteriors": [p.__dict__ for p in posteriors],
        "budget_allocation": alloc.__dict__,
        "uplift_vs_propensity": uplift_cmp,
    }
    print(json.dumps(report, indent=2))

    assert test_metrics["r2"] >= 0.85
    assert alloc.lift_vs_equal_pct > 0.0
    assert uplift_cmp["x_learner"]["qini_coeff"] > uplift_cmp["naive_propensity"]["qini_coeff"]


if __name__ == "__main__":
    main()
