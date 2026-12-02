"""Record the development-phase rehearsal in the local MLflow store (ADR 0004).

Reads the files written by `m08_run.py rehearsal` (2018-2021 fit, 2022-2023 evaluated); it
reads no target and fits nothing. One run per analysis (main, J-1, NS, PP), metrics per model and
per scope, tuning choices as parameters, the output tables as artefacts.

    uv run python notebooks/escalation/m11_mlflow.py
"""

from __future__ import annotations

import sys

import common
import pandas as pd

sys.path.insert(0, str(common.ROOT))

from src.models import tracking  # noqa: E402

EXPERIMENT = "escalation-development"
REHEARSAL = common.OUT / "rehearsal"
ANALYSES = ("main", "j1", "ns", "pp")


def main() -> None:
    gains = pd.read_csv(REHEARSAL / "gains.csv")
    metrics = pd.read_csv(REHEARSAL / "metrics.csv")
    tuning = pd.read_csv(REHEARSAL / "tuning.csv")
    for name in ANALYSES:
        model = {"main": "full", "j1": "full_j1", "ns": "full_ns", "pp": "full_pp"}[name]
        choice = tuning[(tuning["target"] == "y500") & (tuning["model"] == model)].iloc[0]
        params = {"split": "rehearsal 2018-2021 -> 2022-2023", "analysis": name, **{
            k: choice[k] for k in ("num_leaves", "min_data_in_leaf", "lambda_l2", "feature_fraction", "iterations")}}
        with tracking.run(EXPERIMENT, name, params, tags={"phase": "development", "holdout": "unread"}):
            values: dict[str, float] = {}
            for row in gains[gains["analysis"] == name].itertuples():
                values[f"gain_{row.scope}"] = row.gain
                values[f"gain_low_{row.scope}"] = row.low_week_country
            for row in metrics[metrics["analysis"] == name].itertuples():
                values[f"brier_{row.model}_{row.scope}"] = row.brier
                values[f"pr_auc_{row.model}_{row.scope}"] = row.pr_auc
            tracking.log_metrics(values)
            for file in ("gains.csv", "metrics.csv", "tuning.csv", "sensitivities.csv"):
                tracking.log_artifact(REHEARSAL / file)
        print(f"logged: {name}")


if __name__ == "__main__":
    main()
