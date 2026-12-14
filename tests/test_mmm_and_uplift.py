"""Unit, PIT-leakage, and integration tests for adstock, MMM, uplift, optimizer, and API."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from causal_mmm import (
    BayesianRidgeMMM,
    TLearnerUplift,
    XLearnerUplift,
    auuc_and_qini,
    generate_mmm_dataset,
    generate_uplift_dataset,
    geometric_adstock,
    hill_saturation,
    optimize_budget,
)
from causal_mmm.api import app
from causal_mmm.mmm import rolling_pit_backtest, select_channel_specs_in_fold


def test_adstock_and_hill_bounds():
    spend = np.array([100.0, 0.0, 0.0, 0.0])
    ad = geometric_adstock(spend, decay=0.5)
    assert np.allclose(ad, [100.0, 50.0, 25.0, 12.5])

    sat = hill_saturation(ad, half_saturation=50.0, slope=2.0)
    assert np.isclose(sat[1], 0.5)
    assert np.all((sat >= 0.0) & (sat < 1.0))


def test_pit_boundary_rejects_overlap_and_unsorted():
    df, specs, _ = generate_mmm_dataset(n_weeks=100, seed=42)
    mmm = BayesianRidgeMMM(specs).fit(df.iloc[:60], control_cols=["trend", "season_sin", "season_cos"])

    # Overlapping history_df -> df must raise ValueError
    with pytest.raises(ValueError, match="PIT leakage"):
        mmm.predict(df.iloc[55:80], history_df=df.iloc[:60])

    # Unsorted evaluation frame must raise ValueError
    shuffled = df.iloc[60:80].sample(frac=1.0, random_state=1)
    with pytest.raises(ValueError, match="PIT violation"):
        mmm.predict(shuffled, history_df=df.iloc[:60])


def test_future_perturbation_invariance():
    df, specs, _ = generate_mmm_dataset(n_weeks=156, seed=42)
    train_df = df.iloc[:120].copy()
    test_df = df.iloc[120:].copy()
    mmm = BayesianRidgeMMM(specs).fit(train_df, control_cols=["trend", "season_sin", "season_cos"])

    baseline_preds = mmm.predict(test_df, history_df=train_df)

    # Perturb future rows (index >= 10 of test_df): predictions for rows < 10 must be bit-for-bit identical
    perturbed = test_df.copy()
    perturbed.iloc[10:, perturbed.columns.get_loc("search_spend")] *= 5.0
    perturbed.iloc[10:, perturbed.columns.get_loc("revenue")] += 500000.0
    perturbed_preds = mmm.predict(perturbed, history_df=train_df)

    assert np.array_equal(baseline_preds[:10], perturbed_preds[:10])


def test_in_fold_grid_and_rolling_backtest_beats_controls():
    df, _, _ = generate_mmm_dataset(n_weeks=156, seed=42, noise_std=4500.0)
    channels = ["search_spend", "social_spend", "display_spend"]
    controls = ["trend", "season_sin", "season_cos"]

    rep = rolling_pit_backtest(df, channels, controls, cutoffs=(84, 102, 120, 138), horizon=18)
    assert rep["n_folds"] == 4
    assert rep["mean_mmm_rmse"] < rep["mean_controls_rmse"]
    assert rep["mean_rmse_reduction_pct"] > 5.0
    assert 0.70 <= rep["mean_coverage_90"] <= 1.0

    in_fold_specs = select_channel_specs_in_fold(df.iloc[:120], channels, control_cols=controls)
    mmm = BayesianRidgeMMM(in_fold_specs).fit(df.iloc[:120], control_cols=controls)
    alloc = optimize_budget(mmm, total_budget=25000.0, min_share=0.10, max_share=0.65)
    assert abs(sum(alloc.channel_spend.values()) - 25000.0) < 1e-2
    assert alloc.expected_incremental_revenue > alloc.equal_split_revenue


def test_x_learner_beats_naive_propensity_on_qini():
    X_df, treatment, y, _ = generate_uplift_dataset(n=8000, seed=7)
    X = X_df.to_numpy()
    split = 5600
    t_learner = TLearnerUplift().fit(X[:split], treatment[:split], y[:split])
    x_learner = XLearnerUplift().fit(X[:split], treatment[:split], y[:split])

    q_naive = auuc_and_qini(y[split:], treatment[split:], t_learner.predict_treated_propensity(X[split:]))
    q_x = auuc_and_qini(y[split:], treatment[split:], x_learner.predict_uplift(X[split:]))
    assert q_x["qini_coeff"] > q_naive["qini_coeff"]


def test_fastapi_allocate_endpoint():
    client = TestClient(app)
    resp = client.post("/v1/allocate", json={"total_budget": 25000.0, "min_share": 0.10, "max_share": 0.65})
    assert resp.status_code == 200
    body = resp.json()
    assert abs(sum(body["channel_spend"].values()) - 25000.0) <= 0.02
    assert body["lift_vs_equal_pct"] > 0.0
