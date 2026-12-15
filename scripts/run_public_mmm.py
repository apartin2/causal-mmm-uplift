"""Run PIT rolling-origin MMM backtest on PyMC-Marketing's public `mmm_example.csv`."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from causal_mmm import BayesianRidgeMMM, optimize_budget
from causal_mmm.mmm import rolling_pit_backtest, select_channel_specs_in_fold

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "mmm_example.csv"
DATA_URL = "https://raw.githubusercontent.com/pymc-labs/pymc-marketing/main/data/mmm_example.csv"


def main() -> None:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    df["date_week"] = pd.to_datetime(df["date_week"])
    df["trend"] = df["t"] / len(df)
    df["season_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["season_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    df["season_sin2"] = np.sin(4 * np.pi * df["dayofyear"] / 365.25)
    df["season_cos2"] = np.cos(4 * np.pi * df["dayofyear"] / 365.25)

    channels = ["x1", "x2"]
    controls = ["trend", "season_sin", "season_cos", "season_sin2", "season_cos2", "event_1", "event_2"]

    rolling = rolling_pit_backtest(
        df,
        channel_names=channels,
        control_cols=controls,
        target_col="y",
        date_col="date_week",
        cutoffs=(95, 115, 135, 155),
        horizon=20,
    )

    train_df = df.iloc[:139].copy()
    test_df = df.iloc[139:].copy()
    specs = select_channel_specs_in_fold(
        train_df, channels, target_col="y", control_cols=controls, date_col="date_week"
    )
    mmm = BayesianRidgeMMM(specs).fit(train_df, target_col="y", control_cols=controls, date_col="date_week")
    holdout = mmm.evaluate(test_df, target_col="y", history_df=train_df, date_col="date_week")
    posteriors = mmm.channel_posteriors(test_df)

    mean_weekly_spend = float(df[channels].sum(axis=1).mean())
    alloc = optimize_budget(mmm, total_budget=mean_weekly_spend, min_share=0.10, max_share=0.80)

    print(
        json.dumps(
            {
                "dataset": "pymc-marketing/mmm_example.csv (179 weeks)",
                "rolling_pit_backtest": rolling,
                "final_holdout_139_40": holdout,
                "in_fold_specs": [s.__dict__ for s in specs],
                "channel_posteriors": [p.__dict__ for p in posteriors],
                "budget_allocation": alloc.__dict__,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
