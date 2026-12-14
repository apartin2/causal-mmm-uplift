# Causal MMM, Uplift Modeling & Budget Allocation

Production-oriented Marketing Mix Modeling (geometric adstock + Hill saturation + Laplace posterior intervals), T/X-Learner uplift modeling, and constrained budget optimization.

## Planned Series (3 Parts)
1. **Part 1 (Free):** *Adstock, Saturation & Why Naive Regression Lies About Channel ROI* — temporal validation, non-linear carryover, and posterior uncertainty.
2. **Part 2 (Paywalled):** *Propensity vs. Uplift Modeling: Why Targeting High-Propensity Users Wastes Budget* — T-Learner, X-Learner, and Qini curves.
3. **Part 3 (Paywalled):** *Constrained Budget Optimization Under Diminishing Returns* — SLSQP allocation over Hill curves behind a FastAPI decision service.

## Observed Benchmark (`scripts/run_mmm_benchmark.py`)
- **Temporal MMM Holdout (120 train weeks -> 36 held-out weeks, causal adstock warm-start):** `R² = 0.9278`, `RMSE = 2,305.43`, `MAPE = 1.35%`.
- **Channel ROAS (90% Laplace Posterior CI):**
  - `search_spend`: `1.940` `[1.308, 2.573]`
  - `social_spend`: `2.042` `[1.676, 2.407]`
  - `display_spend`: `2.256` `[1.359, 3.153]`
- **Constrained Budget Optimization (`$25,448.77`/wk):** `+5.44%` incremental revenue over equal split (`$53,023.14` vs. `$50,286.31`), equimarginal ROAS `~1.05` across all channels.
- **Uplift vs. Naive Propensity (12k customers, 70/30 split):**
  - `naive_propensity`: Qini `-5.98`, Top-20% uplift `+0.0088`
  - `t_learner`: Qini `22.11`, Top-20% uplift `+0.1706`
  - `x_learner`: Qini `23.92`, Top-20% uplift `+0.1304`

## Quick start
```bash
python -m pip install -e ".[dev]"
pytest -q
python scripts/run_mmm_benchmark.py
uvicorn causal_mmm.api:app --port 8014
```
