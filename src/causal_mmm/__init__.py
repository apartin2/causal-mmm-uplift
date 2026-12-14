"""Causal Marketing Mix Modeling, Uplift Estimation, and Budget Allocation."""

from .adstock import geometric_adstock, hill_saturation
from .allocator import AllocationResult, optimize_budget
from .mmm import BayesianRidgeMMM, ChannelSpec, generate_mmm_dataset
from .uplift import TLearnerUplift, XLearnerUplift, auuc_and_qini, generate_uplift_dataset

__all__ = [
    "AllocationResult",
    "BayesianRidgeMMM",
    "ChannelSpec",
    "TLearnerUplift",
    "XLearnerUplift",
    "auuc_and_qini",
    "generate_mmm_dataset",
    "generate_uplift_dataset",
    "geometric_adstock",
    "hill_saturation",
    "optimize_budget",
]
