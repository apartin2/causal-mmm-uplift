"""End-to-end benchmark for PIT rolling MMM, budget optimization, and Uplift vs. Propensity."""

from __future__ import annotations

import json

from causal_mmm import (
    BayesianRidgeMMM,
    TLearnerUplift,
    XLearnerUplift,
    auuc_and_qini,
    generate_mmm_dataset,
    generate_uplift_dataset,
    optimize_budget,
)
from causal_mmm.mmm import rolling_pit_backtest, select_channel_specs_in_fold


def main() -> None:
    df, _, true_betas = generate_mmm_dataset(n_weeks=156, seed=42, noise_std=4500.0)
    channels = ["search_spend", "social_spend", "display_spend"]
    controls = ["trend", "season_sin", "season_cos"]

    # 1. Expanding-window PIT backtest (in-fold hyperparameter selection, zero test leakage)
    rolling_report = rolling_pit_backtest(df, channels, controls, cutoffs=(84, 102, 120, 138), horizon=18)

    # 2. Final 120->36 split with in-fold specs + budget optimization
    train_df = df.iloc[:120].copy()
    test_df = df.iloc[120:].copy()
    in_fold_specs = select_channel_specs_in_fold(train_df, channels, control_cols=controls)
    mmm = BayesianRidgeMMM(in_fold_specs).fit(train_df, target_col="revenue", control_cols=controls)
    test_metrics = mmm.evaluate(test_df, history_df=train_df)
    posteriors = mmm.channel_posteriors(test_df)

    hist_weekly_budget = float(df[channels].sum(axis=1).mean())
    alloc = optimize_budget(mmm, total_budget=hist_weekly_budget, min_share=0.10, max_share=0.65)

    # 3. Uplift Modeling vs. Naive Propensity Targeting (70/30 split)
    X_df, treatment, y, _ = generate_uplift_dataset(n=12000, seed=42)
    X = X_df.to_numpy()
    split = 8400
    X_tr, t_tr, y_tr = X[:split], treatment[:split], y[:split]
    X_te, t_te, y_te = X[split:], treatment[split:], y[split:]

    t_learner = TLearnerUplift().fit(X_tr, t_tr, y_tr)
    x_learner = XLearnerUplift().fit(X_tr, t_tr, y_tr)

    uplift_cmp = {
        "naive_propensity": auuc_and_qini(y_te, t_te, t_learner.predict_treated_propensity(X_te)),
        "t_learner": auuc_and_qini(y_te, t_te, t_learner.predict_uplift(X_te)),
        "x_learner": auuc_and_qini(y_te, t_te, x_learner.predict_uplift(X_te)),
    }

    report = {
        "rolling_pit_backtest": rolling_report,
        "final_holdout_120_36": test_metrics,
        "in_fold_specs": [s.__dict__ for s in in_fold_specs],
        "true_betas": true_betas,
        "channel_posteriors": [p.__dict__ for p in posteriors],
        "budget_allocation": alloc.__dict__,
        "uplift_vs_propensity": uplift_cmp,
    }
    print(json.dumps(report, indent=2))

    assert rolling_report["mean_rmse_reduction_pct"] > 5.0
    assert alloc.lift_vs_equal_pct > 0.0
    assert uplift_cmp["x_learner"]["qini_coeff"] > uplift_cmp["naive_propensity"]["qini_coeff"]


if __name__ == "__main__":
    main()
