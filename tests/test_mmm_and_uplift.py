"""Unit and integration tests for adstock, MMM, uplift learners, budget optimizer, and API."""

from __future__ import annotations

import numpy as np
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


def test_adstock_and_hill_bounds():
    spend = np.array([100.0, 0.0, 0.0, 0.0])
    ad = geometric_adstock(spend, decay=0.5)
    assert np.allclose(ad, [100.0, 50.0, 25.0, 12.5])

    sat = hill_saturation(ad, half_saturation=50.0, slope=2.0)
    assert np.isclose(sat[1], 0.5)
    assert np.all((sat >= 0.0) & (sat < 1.0))


def test_mmm_temporal_holdout_and_budget_optimizer():
    df, specs, _ = generate_mmm_dataset(n_weeks=156, seed=42)
    train_df, test_df = df.iloc[:120], df.iloc[120:]
    mmm = BayesianRidgeMMM(specs).fit(train_df, control_cols=["trend", "season_sin", "season_cos"])
    metrics = mmm.evaluate(test_df, history_df=train_df)
    assert metrics["r2"] >= 0.85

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
    assert abs(sum(body["channel_spend"].values()) - 25000.0) < 1e-2
    assert body["lift_vs_equal_pct"] > 0.0
