"""Q5, weather at day J: FWI and SPEI-3 coverage at the start points, and what an
ERA5 extraction has to cover (distinct days and grid cells).

Counts only, on every full year; the target is not read.

    uv run python notebooks/escalation/f05_weather.py
"""

from __future__ import annotations

import common
import numpy as np
import pandas as pd
import xarray as xr

LOOKBACKS = (0, 1, 7, 30)
# neighbours tried, nearest first, when the nearest 0.5 deg point is sea or missing
OFFSETS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]


def fwi_coverage(pop: pd.DataFrame) -> pd.DataFrame:
    fwi = common.Fwi()
    i, j, inside = common.fwi_indices(pop["lon"], pop["lat"])
    value, covered = fwi.values(pop["date"], i, j)
    missing = covered & (~np.isfinite(value) | ~inside)
    recovered = np.zeros(len(pop), dtype=bool)
    for di, dj in OFFSETS:
        ni, nj = np.clip(i + di, 0, 104), np.clip(j + dj, 0, 140)
        near, _ = fwi.values(pop["date"], ni, nj)
        recovered |= missing & np.isfinite(near)
    lags_ok = np.ones(len(pop), dtype=bool)
    for lag in range(1, 8):
        v, c = fwi.values(pop["date"] - pd.Timedelta(days=lag), i, j)
        lags_ok &= c | ((pop["date"] - pd.Timedelta(days=lag)).dt.year < 2016).to_numpy()
    return pd.DataFrame({
        "year": pop["year"].to_numpy(), "group": pop["group"].to_numpy(),
        "after_fwi_files": ~covered, "outside_grid": ~inside,
        "missing_at_nearest_point": missing, "recovered_by_a_neighbour": recovered,
        "missing_after_neighbour": missing & ~recovered,
        "files_cover_the_7_previous_days": lags_ok,
        "before_2016_in_the_7_previous_days": (pop["date"] < pd.Timestamp("2016-01-08")).to_numpy(),
    })


def summarise(flags: pd.DataFrame, key: str) -> pd.DataFrame:
    g = flags.drop(columns=[c for c in ("year", "group") if c != key]).groupby(key)
    out = g.sum().astype(int)
    out.insert(0, "n", g.size())
    out["share_missing_at_nearest_point"] = out["missing_at_nearest_point"] / out["n"]
    out["share_missing_after_neighbour"] = out["missing_after_neighbour"] / out["n"]
    return out.reset_index()


def spei_coverage(pop: pd.DataFrame) -> pd.DataFrame:
    """SPEI-3 at the nearest EDO cell for the last dekad ending strictly before J
    (the rule of src/features/daily.spei_daily). Counts of missing values only."""
    from pyproj import Transformer

    files = sorted((common.lake.BRONZE / "edo").glob("sem03_m_edo_*.nc"))
    x, y = Transformer.from_crs("EPSG:4326", common.METRIC_CRS, always_xy=True).transform(
        pop["lon"].to_numpy(), pop["lat"].to_numpy())
    starts, values = [], []
    for path in files:
        with xr.open_dataset(path) as ds:
            da = ds["sem03"]
            if "band" in da.dims:
                da = da.isel(band=0, drop=True)
            cols = pd.Index(da["lon"].values).get_indexer(x, method="nearest")
            rows = pd.Index(da["lat"].values).get_indexer(y, method="nearest")
            # a point more than one 10 km cell away from the nearest centre is outside the grid
            outside = (np.abs(da["lon"].values[cols] - x) > 10_000) | (np.abs(da["lat"].values[rows] - y) > 10_000)
            cube = da.transpose("time", "lat", "lon").values
            at_fires = cube[:, rows, cols]
            at_fires[:, outside] = np.nan
            starts.extend(ds["time"].values)
            values.append(at_fires)
    start = pd.DatetimeIndex(starts)
    val = np.concatenate(values)
    order = np.argsort(start.to_numpy())
    start, val = start[order], val[order]
    end = np.where(start.day < 21, (start + pd.Timedelta(days=9)).to_numpy(), (start + pd.offsets.MonthEnd(0)).to_numpy())
    idx = np.searchsorted(end, pop["date"].to_numpy(), side="left") - 1
    has_dekad = idx >= 0
    picked = np.full(len(pop), np.nan)
    picked[has_dekad] = val[idx[has_dekad], np.flatnonzero(has_dekad)]
    # the product fills cells outside its mask with infinities or implausible values
    missing = ~np.isfinite(picked) | (np.abs(picked) > 5)
    t = pd.DataFrame({"group": pop["group"], "no_previous_dekad_in_files": ~has_dekad, "missing": missing})
    g = t.groupby("group")
    out = g.sum().astype(int)
    out.insert(0, "n", g.size())
    out.loc["total"] = out.sum()
    out["share_missing"] = out["missing"] / out["n"]
    return out.reset_index()


def extraction_needs(pop: pd.DataFrame) -> pd.DataFrame:
    """Distinct UTC days to read (an hourly global store is read by day, not by fire)
    and distinct 0.25 degree cells (a point time-series service is read by cell)."""
    cells = pd.DataFrame({"i": np.round(pop["lat"] / 0.25), "j": np.round(pop["lon"] / 0.25)})
    rows = []
    for label, years in (("train_valid_2018_2023", common.TRAIN_YEARS + common.VALID_YEARS),
                         ("study_2018_2025", common.STUDY_YEARS), ("all_2016_2025", common.ALL_YEARS)):
        sel = pop["year"].isin(years)
        days = pop.loc[sel, "date"]
        for lookback in LOOKBACKS:
            needed = pd.DatetimeIndex(np.unique(np.concatenate(
                [(days - pd.Timedelta(days=k)).to_numpy() for k in range(lookback + 1)])))
            rows.append({"scope": label, "lookback_days": lookback, "fires": int(sel.sum()),
                         "distinct_days": len(needed), "distinct_cells_025": len(cells[sel].drop_duplicates()),
                         "distinct_cell_days": len(pd.DataFrame(
                             {"i": np.tile(cells.loc[sel, "i"], lookback + 1), "j": np.tile(cells.loc[sel, "j"], lookback + 1),
                              "d": np.concatenate([(days - pd.Timedelta(days=k)).to_numpy() for k in range(lookback + 1)])}
                         ).drop_duplicates())})
    return pd.DataFrame(rows)


def local_daily_era5(pop: pd.DataFrame) -> pd.DataFrame:
    """Share of the population covered by the daily ERA5 files already on disk."""
    files = sorted(common.SPIKE_RAW.glob("era5_daily_*.nc"))
    stems = {tuple(p.stem.split("_")[-3:]) for p in files}  # (area, year, month)
    boxes = {"iberia": (44.0, -10.0, 35.5, 4.5), "greece": (42.0, 19.0, 34.5, 30.0)}
    covered = np.zeros(len(pop), dtype=bool)
    month = pop["date"].dt.month.map("{:02d}".format).to_numpy()
    year = pop["year"].astype(str).to_numpy()
    for area, (n, w, s, e) in boxes.items():
        inside = pop["lat"].between(s, n).to_numpy() & pop["lon"].between(w, e).to_numpy()
        have = np.array([(area, y, m) in stems for y, m in zip(year, month, strict=True)])
        covered |= inside & have
    return pd.DataFrame([{"files": len(files), "fires": len(pop), "fires_with_local_daily_era5": int(covered.sum()),
                          "share": float(covered.mean())}])


def main() -> None:
    df = common.load_perimeters()
    pop = common.population(df, years=common.ALL_YEARS)
    partial = common.population(df, years=(2026,))
    flags = fwi_coverage(pd.concat([pop, partial], ignore_index=True))
    common.write(summarise(flags, "year"), "f05_fwi_coverage_by_year.csv")
    common.write(summarise(flags[flags["year"].isin(common.ALL_YEARS)], "group"), "f05_fwi_coverage_by_group.csv")
    common.write(spei_coverage(pop), "f05_spei_coverage.csv")
    common.write(extraction_needs(pop), "f05_extraction_needs.csv")
    common.write(local_daily_era5(pop), "f05_local_daily_era5.csv")


if __name__ == "__main__":
    main()
