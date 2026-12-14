"""Constrained weekly budget allocator over fitted Hill saturation curves."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .adstock import hill_saturation
from .mmm import BayesianRidgeMMM


@dataclass
class AllocationResult:
    """Optimal weekly spend allocation and expected incremental revenue lift."""

    total_budget: float
    channel_spend: dict[str, float]
    marginal_roas: dict[str, float]
    expected_incremental_revenue: float
    equal_split_revenue: float
    lift_vs_equal_pct: float


def _steady_state_revenue(spend_vec: np.ndarray, mmm: BayesianRidgeMMM) -> float:
    if mmm.channel_betas_ is None:
        raise RuntimeError("MMM must be fit before optimize_budget()")
    total = 0.0
    for idx, spec in enumerate(mmm.channels):
        steady_adstock = float(spend_vec[idx]) / (1.0 - spec.decay)
        sat = float(hill_saturation(np.array([steady_adstock]), spec.half_saturation, spec.slope)[0])
        total += float(mmm.channel_betas_[idx]) * sat
    return total


def optimize_budget(
    mmm: BayesianRidgeMMM,
    total_budget: float,
    min_share: float = 0.10,
    max_share: float = 0.65,
) -> AllocationResult:
    """Maximize steady-state incremental revenue subject to budget and channel share bounds."""
    n = len(mmm.channels)
    if total_budget <= 0:
        raise ValueError("total_budget must be > 0")
    if min_share * n > 1.0 or max_share * n < 1.0:
        raise ValueError("Infeasible min_share / max_share for number of channels")

    bounds = [(total_budget * min_share, total_budget * max_share) for _ in range(n)]
    x0 = np.full(n, total_budget / n, dtype=float)
    constraints = [{"type": "eq", "fun": lambda x: float(np.sum(x) - total_budget)}]

    res = minimize(
        lambda x: -_steady_state_revenue(x, mmm),
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    if not res.success:
        raise RuntimeError(f"Budget optimization failed: {res.message}")

    opt_spend = res.x
    opt_rev = _steady_state_revenue(opt_spend, mmm)
    eq_rev = _steady_state_revenue(x0, mmm)
    lift_pct = ((opt_rev - eq_rev) / max(eq_rev, 1e-6)) * 100.0

    # Scale-invariant finite-difference marginal ROAS at optimum (+1% of total_budget)
    eps = max(1e-4, 0.01 * float(total_budget))
    marginal: dict[str, float] = {}
    for idx, spec in enumerate(mmm.channels):
        bumped = opt_spend.copy()
        bumped[idx] += eps
        marginal[spec.name] = round((_steady_state_revenue(bumped, mmm) - opt_rev) / eps, 3)

    return AllocationResult(
        total_budget=round(float(total_budget), 2),
        channel_spend={spec.name: round(float(opt_spend[i]), 2) for i, spec in enumerate(mmm.channels)},
        marginal_roas=marginal,
        expected_incremental_revenue=round(opt_rev, 2),
        equal_split_revenue=round(eq_rev, 2),
        lift_vs_equal_pct=round(lift_pct, 2),
    )
