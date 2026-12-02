"""Daily weather at the start point of each fire, from J-7 to J+2.

Writes <WILDFIRE_INTERIM>/escalation/weather_daily.parquet, one row per fire of
the study population and offset (day minus start date J, -7 to +2):

    fire_id      fire_event_key of fact_fireevent
    offset       days from J
    date         UTC day
    tmax, tmean  maximum and mean of the 24 hourly 2 m temperatures, degC
    rh_min       minimum hourly relative humidity, percent
    wind10_mean  mean of the hourly 10 m wind speed sqrt(u^2 + v^2), m/s
    wind10_max   maximum of the same hourly speed, m/s
    gust_max     maximum hourly 10 m wind gust of the day, m/s
    precip_sum   total precipitation of the day, mm
    fwi          daily FWI of the local 0.5 degree files, nearest grid point to
                 the centroid, missing where the product masks that point (no
                 neighbour is substituted)
    spei3        SPEI-3 of the last dekad ending strictly before J, at the EDO
                 cell nearest to the centroid: one value per fire, repeated on
                 its ten rows

Days are UTC days. Temperature, dew point and wind are instantaneous: day D
takes the stamps D 00:00 to D 23:00. Precipitation and gusts are stamped at the
end of the hour they cover: day D takes the stamps D 01:00 to D+1 00:00. A day
with fewer than 24 values of a field is missing for that field.

Weather comes from the ERA5 point series downloaded by e01_weather_cds.py, at
the 0.25 degree cell nearest to the centroid of the mapped perimeter. Rows after
J describe the days following the start: whether a model may use them is for the
protocol to say, not for this table. The final burnt area is in no column.

    uv run python notebooks/escalation/e01_weather_build.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import common
import e01_weather_cds as cds
import numpy as np
import pandas as pd
import xarray as xr

OFFSETS = range(-7, 3)
TARGET = common.lake.INTERIM / "escalation" / "weather_daily.parquet"
EDO_DIR = common.lake.BRONZE / "edo"
DAILY = ["tmax", "tmean", "rh_min", "wind10_mean", "wind10_max", "gust_max", "precip_sum"]
COLUMNS = ["fire_id", "offset", "date", *DAILY, "fwi", "spei3"]
SPEI_LIMIT = 5.0  # the product fills cells outside its mask with infinities or implausible values
WORKERS = 6


def saturation_vapour_pressure(t_celsius):
    """Magnus formula in hPa, coefficients of Alduchov and Eskridge (1996), as in src/ingest/era5_daily.py."""
    return 6.1094 * np.exp(17.625 * t_celsius / (t_celsius + 243.04))


def relative_humidity(t_celsius, dewpoint_celsius):
    """RH (percent) = 100 * es(dew point) / es(temperature), clipped to 0-100."""
    rh = 100.0 * saturation_vapour_pressure(dewpoint_celsius) / saturation_vapour_pressure(t_celsius)
    return np.clip(rh, 0.0, 100.0)


def hourly_fields(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Instantaneous and accumulated hourly fields, each indexed by a stamp inside its UTC day."""
    t = h["t2m"].astype("float64") - 273.15
    td = h["d2m"].astype("float64") - 273.15
    instant = pd.DataFrame({"t": t, "rh": relative_humidity(t, td),
                            "ws": np.hypot(h["u10"].astype("float64"), h["v10"].astype("float64"))}, index=h.index)
    # a stamp H covers (H-1, H]: shifting it back one hour puts it in the day it describes
    accumulated = pd.DataFrame({"gust": h["fg10"].astype("float64").to_numpy(),
                                "rain": (h["tp"].astype("float64") * 1000.0).clip(lower=0.0).to_numpy()},
                               index=h.index - pd.Timedelta(hours=1))
    return instant, accumulated


def daily(h: pd.DataFrame) -> pd.DataFrame:
    """UTC daily values from the hourly series of one point (columns of the CDS answer, K, m/s, m)."""
    instant, accumulated = hourly_fields(h)
    a = instant.groupby(instant.index.floor("D"))
    b = accumulated.groupby(accumulated.index.floor("D"))
    full_a, full_b = a.count() == 24, b.count() == 24
    mean, high, low = a.mean(), a.max(), a.min()
    out_a = pd.DataFrame({
        "tmax": high["t"].where(full_a["t"]), "tmean": mean["t"].where(full_a["t"]),
        "rh_min": low["rh"].where(full_a["rh"]),
        "wind10_mean": mean["ws"].where(full_a["ws"]), "wind10_max": high["ws"].where(full_a["ws"]),
    })
    out_b = pd.DataFrame({
        "gust_max": b["gust"].max().where(full_b["gust"]), "precip_sum": b["rain"].sum().where(full_b["rain"]),
    })
    return out_a.join(out_b, how="left")[DAILY]


def long_table(fires: pd.DataFrame) -> pd.DataFrame:
    """One row per fire and offset."""
    offsets = np.array(list(OFFSETS))
    out = fires.loc[fires.index.repeat(len(offsets))].reset_index(drop=True)
    out["offset"] = np.tile(offsets, len(fires)).astype("int8")
    out["start"] = out["date"]
    out["date"] = out["start"] + pd.to_timedelta(out["offset"].astype("int64"), unit="D")
    return out


def cell_rows(job: tuple[float, float, pd.DataFrame]) -> pd.DataFrame:
    lat, lon, wanted = job
    values = daily(cds.read_cell(cds.cell_path(lat, lon), lat, lon))
    picked = values.reindex(pd.DatetimeIndex(wanted["date"]))
    picked.index = wanted.index
    return picked


def weather(rows: pd.DataFrame, workers: int = WORKERS) -> pd.DataFrame:
    jobs = [(lat, lon, g[["date"]]) for (lat, lon), g in rows.groupby(["cell_lat", "cell_lon"])]
    absent = [(lat, lon) for lat, lon, _ in jobs if not cds.is_done((lat, lon))]
    if absent:
        raise SystemExit(f"{len(absent)} of {len(jobs)} cells are not downloaded, first {absent[:3]}: "
                         "run e01_weather_cds.py again")
    parts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, part in enumerate(pool.map(cell_rows, jobs, chunksize=8), start=1):
            parts.append(part)
            if k % 500 == 0 or k == len(jobs):
                print(f"cells aggregated {k}/{len(jobs)}", flush=True)
    return pd.concat(parts).sort_index()


def fwi_values(rows: pd.DataFrame) -> np.ndarray:
    """FWI of each row's day at the 0.5 degree point nearest to the centroid."""
    i, j, inside = common.fwi_indices(rows["lon"], rows["lat"])
    value, covered = common.Fwi().values(rows["date"], i, j)
    return np.where(inside & covered & np.isfinite(value), value, np.nan)


def spei3_values(fires: pd.DataFrame) -> np.ndarray:
    """SPEI-3 per fire: the rule of src/features/daily.spei_daily (last dekad ending strictly before J),
    read at the fire points only instead of every cell on every date."""
    from pyproj import Transformer

    files = sorted(EDO_DIR.glob("sem03_m_edo_*.nc"))
    if not files:
        raise FileNotFoundError(f"no EDO SPEI-3 files in {EDO_DIR}: set WILDFIRE_BRONZE")
    x, y = Transformer.from_crs("EPSG:4326", common.METRIC_CRS, always_xy=True).transform(
        fires["lon"].to_numpy(), fires["lat"].to_numpy())
    starts, values = [], []
    for path in files:
        with xr.open_dataset(path) as ds:
            da = ds["sem03"]
            if "band" in da.dims:
                da = da.isel(band=0, drop=True)
            cols = pd.Index(da["lon"].values).get_indexer(x, method="nearest")
            lines = pd.Index(da["lat"].values).get_indexer(y, method="nearest")
            # more than one 10 km cell away from the nearest centre is outside the grid
            outside = (np.abs(da["lon"].values[cols] - x) > 10_000) | (np.abs(da["lat"].values[lines] - y) > 10_000)
            at_fires = da.transpose("time", "lat", "lon").values[:, lines, cols].astype("float64")
            at_fires[:, outside] = np.nan
            starts.extend(ds["time"].values)
            values.append(at_fires)
    start = pd.DatetimeIndex(starts)
    val = np.concatenate(values)
    order = np.argsort(start.to_numpy())
    start, val = start[order], val[order]
    end = np.where(start.day < 21, (start + pd.Timedelta(days=9)).to_numpy(),
                   (start + pd.offsets.MonthEnd(0)).to_numpy())
    idx = np.searchsorted(end, fires["date"].to_numpy(), side="left") - 1
    picked = np.full(len(fires), np.nan)
    ok = idx >= 0
    picked[ok] = val[idx[ok], np.flatnonzero(ok)]
    picked[~np.isfinite(picked) | (np.abs(picked) > SPEI_LIMIT)] = np.nan
    return picked


def main() -> None:
    fires = cds.fires()
    fires["spei3"] = spei3_values(fires)
    rows = long_table(fires)
    out = rows[["fire_id", "offset", "date"]].join(weather(rows))
    out["fwi"] = fwi_values(rows)
    out["spei3"] = rows["spei3"]
    out = out[COLUMNS].sort_values(["fire_id", "offset"]).reset_index(drop=True)
    floats = [*DAILY, "fwi", "spei3"]
    out[floats] = out[floats].astype("float32")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    tmp = TARGET.with_suffix(".tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(TARGET)
    print(f"{TARGET}: {len(out)} rows, {out['fire_id'].nunique()} fires")
    print(out[floats].isna().sum().to_string())


if __name__ == "__main__":
    main()
