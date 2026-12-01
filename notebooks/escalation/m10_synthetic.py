"""Synthetic fires with a known answer, to prove the pipeline without the real target.

- planted: the target depends on day-J wind and humidity and on the slope, which no
  reference sees, plus a little on the FWI: G must be clearly positive;
- null: the target is independent of every column: G must be near zero;
- shuffled: the planted target moved by whole ISO week x country blocks, so that the
  clustering stays and the link with the variables goes: the signal must disappear.

    uv run python notebooks/escalation/m10_synthetic.py                     # small settings, about a minute
    uv run python notebooks/escalation/m10_synthetic.py --protocol          # protocol settings, hours
"""

from __future__ import annotations

import argparse
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import common
import m00_spec as spec
import m01_features as features
import m04_metrics as metrics
import m05_holdout as holdout
import m08_run as program
import numpy as np
import pandas as pd

SMALL_SETTINGS = spec.Settings(
    num_leaves=(7,), min_data_in_leaf=(50,), lambda_l2=(1.0, 10.0), feature_fraction=(1.0,), max_iterations=150,
    seeds=(0, 1), num_threads=2, b3_radii_km=(50.0, 100.0), b3_weights=(30.0,), replicates=500, permutations=3,
)
# country, latitude, longitude of the centre of the synthetic cloud
PLACES = (("ES", 40.0, -4.0), ("PT", 39.5, -8.0), ("FR", 44.0, 3.0), ("IT", 42.0, 13.0), ("GR", 39.0, 22.0),
          ("TR", 39.0, 32.0), ("RO", 45.5, 25.0), ("BA", 44.0, 18.0))
WEATHER_SCALE = {"tmax": (28, 5), "tmean": (22, 5), "rh_min": (35, 12), "wind10_mean": (3.5, 1.2),
                 "wind10_max": (6, 2), "gust_max": (11, 3), "precip_sum": (1, 1)}
BASE_RATE = 0.12


def synthetic_assembly(fires_per_year: int = 500, signal: str = "planted", seed: int = 0) -> features.Assembly:
    rng = np.random.default_rng(seed)
    years = np.repeat(np.array(common.STUDY_YEARS), fires_per_year)
    n = len(years)
    place = rng.integers(0, len(PLACES), n)
    country = np.array([PLACES[k][0] for k in place])
    day = rng.integers(150, 280, n)  # June to early October
    frame = pd.DataFrame({
        "fire_id": [f"SYN_{k:06d}" for k in range(n)],
        "date": pd.to_datetime([f"{a}-01-01" for a in years]) + pd.to_timedelta(day, unit="D"),
        "year": years.astype("int64"),
        "group": [common.GROUP_OF[c] for c in country],
        "country_key": country,
        "lon": np.array([PLACES[k][2] for k in place]) + rng.normal(0, 1.5, n),
        "lat": np.array([PLACES[k][1] for k in place]) + rng.normal(0, 1.0, n),
    })
    columns: dict[str, np.ndarray] = {}
    for offset in (*spec.UP_TO_J, *spec.LEAD):
        for variable, (mean, deviation) in WEATHER_SCALE.items():
            columns[spec.column(variable, offset)] = rng.normal(mean, deviation, n)
        columns[spec.column(spec.FWI, offset)] = rng.gamma(2.0, 9.0, n)
    columns[spec.SPEI] = rng.normal(0, 1, n)
    for name in spec.STATIC:
        columns[name] = rng.gamma(2.0, 1.0, n)
    columns[spec.MONTH] = frame["date"].dt.month.to_numpy().astype("int64")
    columns[spec.COUNTRY] = features.country_codes(country)
    frame = pd.concat([frame, pd.DataFrame(columns)], axis=1).sort_values(["date", "fire_id"]).reset_index(drop=True)

    def standard(name: str) -> np.ndarray:
        v = frame[name].to_numpy()
        return (v - v.mean()) / v.std()

    if signal == "null":
        probability = np.full(n, BASE_RATE)
    elif signal == "planted":
        score = (1.2 * standard("wind10_mean_j0") - 1.0 * standard("rh_min_j0") + 0.8 * standard("slope_mean")
                 + 0.4 * standard("fwi_j0"))
        low, high = -20.0, 20.0
        for _ in range(100):  # intercept giving the base rate
            middle = (low + high) / 2
            if np.mean(1 / (1 + np.exp(-(score + middle)))) > BASE_RATE:
                high = middle
            else:
                low = middle
        probability = 1 / (1 + np.exp(-(score + low)))
    else:
        raise ValueError(f"unknown signal {signal}")
    large = rng.random(n) < probability
    frame["y500"] = large.astype("float64")
    frame["y1000"] = (large & (rng.random(n) < 0.6)).astype("float64")
    return features.Assembly(frame)


def shuffle_target_by_block(assembly: features.Assembly, seed: int = 42) -> features.Assembly:
    """Deal the targets of whole ISO week x country blocks, in random order, over the fires."""
    frame = assembly.frame
    _, block = np.unique(metrics.block_keys(frame["date"], frame["country_key"]), return_inverse=True)
    rank = np.random.default_rng(seed).permutation(block.max() + 1)
    receive = np.argsort(block, kind="stable")
    give = np.argsort(rank[block], kind="stable")
    out = frame.copy()
    for name in spec.TARGET_HA:
        values = frame[name].to_numpy()
        shuffled = np.empty_like(values)
        shuffled[receive] = values[give]
        out[name] = shuffled
    return replace(assembly, frame=out)


def run_synthetic(assembly: features.Assembly, settings: spec.Settings, folder: Path,
                  analyses: tuple[str, ...] | None = ("main", "j1", "ns"),
                  with_exploratory: bool = False) -> program.Report:
    """The single pass on synthetic fires, with its own throwaway lock folder."""
    token = holdout.open_single_pass(True, lambda: "synthetic", folder / "pass")
    return program.run_program(assembly, spec.HOLDOUT_SPLIT, settings, token, analyses=analyses,
                               with_exploratory=with_exploratory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol", action="store_true", help="protocol grid, iterations, seeds and replicates")
    parser.add_argument("--fires-per-year", type=int, default=500)
    parser.add_argument("--cases", nargs="+", default=["planted", "null", "shuffled"])
    args = parser.parse_args()
    settings = spec.PROTOCOL_SETTINGS if args.protocol else SMALL_SETTINGS
    for case in args.cases:
        start = time.time()
        assembly = synthetic_assembly(args.fires_per_year, "planted" if case == "shuffled" else case)
        if case == "shuffled":
            assembly = shuffle_target_by_block(assembly)
        with tempfile.TemporaryDirectory() as folder:
            report = run_synthetic(assembly, settings, Path(folder))
        print(f"\n== {case} ({time.time() - start:.0f} s): {report.verdict.headline}")
        columns = ["analysis", "scope", "gain", "low_week_country", "high_week_country", "low_week"]
        print(report.tables["gains.csv"][columns].to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
