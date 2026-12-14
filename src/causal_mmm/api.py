"""FastAPI decision service exposing MMM attribution and constrained budget optimization."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .allocator import optimize_budget
from .mmm import BayesianRidgeMMM, generate_mmm_dataset

app = FastAPI(title="Causal MMM & Budget Allocation Service", version="0.1.0")

_DF, _SPECS, _ = generate_mmm_dataset(n_weeks=156, seed=42)
_MMM = BayesianRidgeMMM(_SPECS).fit(_DF, target_col="revenue", control_cols=["trend", "season_sin", "season_cos"])


class AllocateRequest(BaseModel):
    total_budget: float = Field(default=25500.0, gt=0)
    min_share: float = Field(default=0.10, ge=0.0, le=0.5)
    max_share: float = Field(default=0.65, ge=0.2, le=1.0)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/mmm/summary")
def mmm_summary() -> dict:
    return {
        "metrics_in_sample": _MMM.evaluate(_DF),
        "channels": [p.__dict__ for p in _MMM.channel_posteriors(_DF)],
    }


@app.post("/v1/allocate")
def allocate(req: AllocateRequest) -> dict:
    res = optimize_budget(_MMM, total_budget=req.total_budget, min_share=req.min_share, max_share=req.max_share)
    return res.__dict__
