"""Q5, alternative route: the CDS point time-series of ERA5, timed on three cells.

Same reanalysis, but one request returns the whole period for one 0.25 degree
cell, so the cost scales with distinct cells instead of distinct days. Needs a
CDS key (src/config.py) and the dataset licence accepted on the account. The
answers are written to a temporary folder and discarded. The three cells are
drawn at random among the fire cells of August 2021, so timings differ between
runs; a request already served by the CDS comes back much faster.

    uv run python notebooks/escalation/f07_cds_timeseries.py     # needs f05 outputs
"""

from __future__ import annotations

import tempfile
import time
from datetime import date
from pathlib import Path

import common
import numpy as np
import pandas as pd

from src import config

DATASET = "reanalysis-era5-single-levels-timeseries"
VARIABLES = [
    "2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind",
    "10m_v_component_of_wind", "total_precipitation", "10m_wind_gust_since_previous_post_processing",
]
PERIOD = "2017-12-01/2025-12-31"  # study years plus the antecedent window
N_POINTS = 3


def sample_cells() -> pd.DataFrame:
    pop = common.population(common.load_perimeters(), years=(2021,))
    aug = pop[pop["date"].dt.month == 8].sort_values("id")
    cells = pd.DataFrame({"lat": np.round(aug["lat"] / 0.25) * 0.25, "lon": np.round(aug["lon"] / 0.25) * 0.25})
    cells = cells.drop_duplicates().reset_index(drop=True)
    # unseeded on purpose: the service caches identical requests, so a fixed sample
    # would time the cache on every run after the first
    return cells.sample(N_POINTS)


def main() -> None:
    client = config.cds_client("cds", quiet=True, progress=False)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, (_, cell) in enumerate(sample_cells().iterrows()):
            target = Path(tmp) / f"point_{k}.zip"
            request = {"variable": VARIABLES, "location": {"latitude": float(cell["lat"]), "longitude": float(cell["lon"])},
                       "date": [PERIOD], "data_format": "csv"}
            t0 = time.perf_counter()
            try:
                client.retrieve(DATASET, request, str(target))
                status, size = "ok", target.stat().st_size / 1e6
            except Exception as exc:  # cdsapi raises bare exceptions (licence, queue, request shape)
                status, size = f"failed: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}", float("nan")
            rows.append({"measured_on": date.today().isoformat(), "point": k, "lat": float(cell["lat"]),
                         "lon": float(cell["lon"]), "period": PERIOD,
                         "variables": len(VARIABLES), "status": status, "mb": size, "seconds": time.perf_counter() - t0})
    out = common.write(pd.DataFrame(rows), "f07_cds_timeseries_sample.csv")
    ok = out[out["status"] == "ok"]
    if ok.empty:
        return
    needs = pd.read_csv(common.OUT / "f05_extraction_needs.csv")
    cells = needs[needs["lookback_days"] == 0][["scope", "distinct_cells_025"]].copy()
    cells["requests"] = cells["distinct_cells_025"]
    cells["gb_if_full_period"] = cells["requests"] * ok["mb"].mean() / 1000.0
    cells["hours_one_request_at_a_time"] = cells["requests"] * ok["seconds"].mean() / 3600.0
    common.write(cells.drop(columns="distinct_cells_025"), "f07_cds_timeseries_extrapolation.csv")


if __name__ == "__main__":
    main()
