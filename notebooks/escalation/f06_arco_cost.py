"""Q5, cost of ARCO-ERA5: exact transfer volume for the fires of one summer month,
a timed extraction on a bounded sample, and the extrapolation to the whole population.

The store holds one chunk per hour and variable for the whole globe, so volume and
time depend on the distinct hours read, not on the number of fires. Chunk sizes
come from HEAD requests (no download). The timed part downloads about 100 MB
(hard cap MAX_TIMED_BYTES) and keeps nothing on disk.

    uv run python notebooks/escalation/f06_arco_cost.py     # needs f05 outputs
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import common
import numpy as np
import pandas as pd

from src.ingest import era5_arco

SAMPLE_YEAR, SAMPLE_MONTH = 2021, 8  # a training summer
LOOKBACK_DAYS = 7
TIMED_HOURS = range(8, 16)  # 8 UTC hours of the sample day with the most fires
WORKERS = 8
MAX_TIMED_BYTES = 150e6
EXTRA_VARIABLES = [
    "instantaneous_10m_wind_gust", "10m_wind_gust_since_previous_post_processing",
    "volumetric_soil_water_layer_1", "boundary_layer_height", "surface_pressure",
    "100m_u_component_of_wind", "leaf_area_index_high_vegetation",
]
STATIC_VARIABLES = [
    "geopotential_at_surface", "land_sea_mask", "high_vegetation_cover", "low_vegetation_cover",
    "type_of_high_vegetation", "type_of_low_vegetation", "standard_deviation_of_orography",
    "slope_of_sub_gridscale_orography", "lake_cover",
]


def chunk_url(store: era5_arco.Store, var: str, when: pd.Timestamp) -> str:
    return f"{store.base}/{var}/{era5_arco.time_index(when)}.0.0"


def head_sizes(urls: list[str]) -> np.ndarray:
    import requests

    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=5))

    def size(url: str) -> float:
        r = session.head(url, timeout=60)
        return float(r.headers["Content-Length"]) if r.status_code == 200 else float("nan")

    with ThreadPoolExecutor(max_workers=16) as pool:
        return np.array(list(pool.map(size, urls)))


def store_inventory(store: era5_arco.Store, info: dict) -> pd.DataFrame:
    arrays = [k.split("/")[0] for k in store.meta() if k.endswith("/.zarray")]
    single = [a for a in arrays if store.meta()[f"{a}/.zarray"]["chunks"] == [1, 721, 1440]]
    common.write(pd.DataFrame({"variable": sorted(single)}), "f06_arco_single_level_variables.csv")
    return pd.DataFrame([
        ("measured_on", date.today().isoformat()),
        ("arrays in the store", len(arrays)),
        ("arrays chunked one hour x one global level", len(single)),
        ("valid_time_stop", info["valid_time_stop"]),
        ("last_updated", info["last_updated"]),
    ], columns=["item", "value"])


def one_hour_sizes(store: era5_arco.Store) -> pd.DataFrame:
    when = pd.Timestamp(SAMPLE_YEAR, SAMPLE_MONTH, 15, 12)
    rows = [("core", v) for v in era5_arco.VARIABLES.values()]
    rows += [("extra", v) for v in EXTRA_VARIABLES] + [("static", v) for v in STATIC_VARIABLES]
    rows = [(k, v) for k, v in rows if f"{v}/.zarray" in store.meta()]
    sizes = head_sizes([chunk_url(store, v, when) for _, v in rows])
    return pd.DataFrame({"kind": [k for k, _ in rows], "variable": [v for _, v in rows], "mb_per_hour": sizes / 1e6})


def sample_fires() -> pd.DataFrame:
    pop = common.population(common.load_perimeters(), years=(SAMPLE_YEAR,))
    return pop[pop["date"].dt.month == SAMPLE_MONTH].reset_index(drop=True)


def month_volume(store: era5_arco.Store, fires: pd.DataFrame) -> pd.DataFrame:
    days = pd.DatetimeIndex(np.unique(np.concatenate(
        [(fires["date"] - pd.Timedelta(days=k)).to_numpy() for k in range(LOOKBACK_DAYS + 1)])))
    hours = [d + pd.Timedelta(hours=h) for d in days for h in range(24)]
    names = list(era5_arco.VARIABLES.values())
    sizes = head_sizes([chunk_url(store, v, h) for v in names for h in hours]).reshape(len(names), len(hours))
    rows = [{"variable": v, "chunks": len(hours), "missing_chunks": int(np.isnan(s).sum()),
             "total_mb": float(np.nansum(s) / 1e6), "mb_per_chunk": float(np.nanmean(s) / 1e6)}
            for v, s in zip(names, sizes, strict=True)]
    out = pd.DataFrame(rows)
    out.insert(0, "fires", len(fires))
    out.insert(1, "days", len(days))
    return out


def timed_extraction(store: era5_arco.Store, fires: pd.DataFrame) -> pd.DataFrame:
    day = fires["date"].value_counts().sort_index().idxmax()
    at_day = fires[fires["date"] == day]
    rows = np.round((90.0 - at_day["lat"].to_numpy()) / 0.25).astype(int)
    cols = np.round(np.mod(at_day["lon"].to_numpy(), 360.0) / 0.25).astype(int) % 1440
    tasks = [(v, day + pd.Timedelta(hours=h)) for h in TIMED_HOURS for v in era5_arco.VARIABLES.values()]
    sizes = head_sizes([chunk_url(store, v, t) for v, t in tasks])
    total = float(sizes.sum())
    if not total < MAX_TIMED_BYTES:
        raise SystemExit(f"timed sample would read {total / 1e6:.0f} MB, above the cap")

    def job(task):
        var, when = task
        return store.field(var, era5_arco.time_index(when))[rows, cols]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        values = np.array(list(pool.map(job, tasks)))
    seconds = time.perf_counter() - t0
    return pd.DataFrame([{
        "measured_on": date.today().isoformat(), "sample_day": day.date().isoformat(), "fires_that_day": len(at_day),
        "hours": len(TIMED_HOURS), "variables": len(era5_arco.VARIABLES), "chunks": len(tasks), "workers": WORKERS,
        "mb_downloaded": total / 1e6, "seconds": seconds, "mb_per_second": total / 1e6 / seconds,
        "seconds_per_chunk": seconds / len(tasks), "values_extracted": int(values.size),
        "non_finite_values": int((~np.isfinite(values)).sum()),
    }])


def extrapolate(volume: pd.DataFrame, timed: pd.DataFrame) -> pd.DataFrame:
    needs = pd.read_csv(common.OUT / "f05_extraction_needs.csv")
    mb = float(volume["total_mb"].sum() / volume["chunks"].sum())
    spc = float(timed["seconds_per_chunk"].iloc[0])
    month = {"scope": f"sample_month_{SAMPLE_YEAR}_{SAMPLE_MONTH:02d}", "lookback_days": LOOKBACK_DAYS,
             "fires": int(volume["fires"].iloc[0]), "distinct_days": int(volume["days"].iloc[0])}
    t = pd.concat([pd.DataFrame([month]), needs[["scope", "lookback_days", "fires", "distinct_days"]]], ignore_index=True)
    rows = []
    for hours_per_day in (24, 4):
        u = t.copy()
        u["hours_per_day"] = hours_per_day
        u["chunks"] = u["distinct_days"] * hours_per_day * len(era5_arco.VARIABLES)
        u["gb_transferred"] = u["chunks"] * mb / 1000.0
        u["hours_of_download"] = u["chunks"] * spc / 3600.0
        rows.append(u)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    store = era5_arco.Store()
    info = store.check_store()
    common.write(store_inventory(store, info), "f06_arco_store.csv")
    common.write(one_hour_sizes(store), "f06_arco_mb_per_hour.csv")
    fires = sample_fires()
    volume = common.write(month_volume(store, fires), "f06_arco_sample_month_volume.csv")
    timed = common.write(timed_extraction(store, fires), "f06_arco_timed_sample.csv")
    common.write(extrapolate(volume, timed), "f06_arco_extrapolation.csv")


if __name__ == "__main__":
    main()
