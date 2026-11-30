"""Checks of the daily weather table and of its source against ARCO-ERA5.

Default run, on local files only: shape (one row per fire and offset), columns,
identifiers, missing values, physical bounds, and two independent
recomputations (daily weather with src/ingest/era5_daily.hourly_to_daily,
SPEI-3 with src/features/daily.spei_daily). It also re-reads the verdict of the
ARCO-ERA5 comparison. Exits with an error when a check fails.

`--arco` reads 30 summer days of ARCO-ERA5 for three cells (about 11 GB
transferred, a few megabytes kept) and compares them with the CDS point series,
hour by hour and day by day. `--arco-only` stops there, to run before the full
download.

    uv run python notebooks/escalation/e01_weather_check.py --arco-only
    uv run python notebooks/escalation/e01_weather_check.py
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import common
import e01_weather_build as build
import e01_weather_cds as cds
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

from src.features.daily import spei_daily
from src.ingest import era5_arco, era5_daily

ARCO_START, ARCO_DAYS = "2021-07-01", 30
ARCO_VARIABLES = {**era5_arco.VARIABLES, "fg10": cds.VARIABLES["fg10"]}
ARCO_CACHE = cds.RAW_DIR.parent / "arco_check.parquet"
ARCO_WORKERS = 12
MAX_TEMPERATURE_MAD = 0.5  # degC, mean absolute difference
MAX_WIND_RELATIVE_MAD = 0.10  # mean absolute difference over the ARCO mean
TEMPERATURE = ("t2m", "d2m", "tmax", "tmean")
WIND = ("wind10", "gust", "wind10_mean", "wind10_max", "gust_max")
BOUNDS = {
    "tmax": (-60.0, 60.0), "tmean": (-60.0, 55.0), "rh_min": (0.0, 100.0), "wind10_mean": (0.0, 50.0),
    "wind10_max": (0.0, 60.0), "gust_max": (0.0, 100.0), "precip_sum": (0.0, 600.0), "fwi": (0.0, 250.0),
    "spei3": (-build.SPEI_LIMIT, build.SPEI_LIMIT),
}
SAMPLE_CELLS, SPEI_BATCHES, SPEI_BATCH = 25, 6, 4


# ---------------------------------------------------------------- ARCO comparison
def arco_hourly(cells: list[tuple[float, float]]) -> pd.DataFrame:
    """Hourly ARCO-ERA5 values at the cells, one extra hour to close the last day's rain and gusts."""
    hours = pd.date_range(ARCO_START, periods=ARCO_DAYS * 24 + 1, freq="h")
    if ARCO_CACHE.exists():
        cached = pd.read_parquet(ARCO_CACHE)
        have = set(cached[["cell_lat", "cell_lon"]].drop_duplicates().itertuples(index=False, name=None))
        if set(cells) <= have and len(cached) == len(hours) * len(have):
            return cached
    store = era5_arco.Store()
    store.check_store()
    if store.meta()[f"{ARCO_VARIABLES['fg10']}/.zarray"]["chunks"] != [1, 721, 1440]:
        raise RuntimeError("ARCO store layout drifted: gust chunking changed")
    rows, cols = [], []
    for lat, lon in cells:
        r, c = era5_arco.crop_indices([lat, lon, lat, lon])
        rows.append(int(r[0]))
        cols.append(int(c[0]))
    tasks = [(k, v) for k in range(len(hours)) for v in ARCO_VARIABLES]
    values = {v: np.empty((len(hours), len(cells)), dtype="float32") for v in ARCO_VARIABLES}

    def job(task):
        k, var = task
        values[var][k] = store.field(ARCO_VARIABLES[var], era5_arco.time_index(hours[k]))[rows, cols]

    with ThreadPoolExecutor(max_workers=ARCO_WORKERS) as pool:
        for n, _ in enumerate(pool.map(job, tasks), start=1):
            if n % 500 == 0 or n == len(tasks):
                print(f"ARCO chunks {n}/{len(tasks)}", flush=True)
    out = pd.concat([pd.DataFrame({"time": hours, "cell_lat": lat, "cell_lon": lon,
                                   **{v: values[v][:, i] for v in ARCO_VARIABLES}})
                     for i, (lat, lon) in enumerate(cells)], ignore_index=True)
    ARCO_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(ARCO_CACHE, index=False)
    return out


def hourly_quantities(h: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "t2m": h["t2m"] - 273.15, "d2m": h["d2m"] - 273.15, "u10": h["u10"], "v10": h["v10"],
        "wind10": np.hypot(h["u10"], h["v10"]), "gust": h["fg10"], "rain_mm": h["tp"] * 1000.0,
    }, index=h.index).astype("float64")


def differences(level: str, cell: str, reference: pd.DataFrame, candidate: pd.DataFrame) -> list[dict]:
    rows = []
    for v in reference.columns:
        d = (candidate[v] - reference[v]).to_numpy(dtype="float64")
        if not np.isfinite(d).all():
            raise ValueError(f"{level} {v} at {cell}: non-finite difference")
        mean_ref = float(reference[v].abs().mean())
        rows.append({"level": level, "cell": cell, "variable": v, "n": len(d), "mean_reference": mean_ref,
                     "mean_difference": float(d.mean()), "mean_abs_difference": float(np.abs(d).mean()),
                     "max_abs_difference": float(np.abs(d).max()),
                     "relative_mean_abs_difference": float(np.abs(d).mean() / mean_ref) if mean_ref else np.nan})
    return rows


def compare_arco() -> pd.DataFrame:
    cells = cds.comparison_cells(cds.fires())
    for cell in cells:
        if not cds.is_done(cell):
            cds.RAW_DIR.mkdir(parents=True, exist_ok=True)
            cds.fetch(cell)
    arco = arco_hourly(cells)
    rows = []
    pooled: dict[str, list[tuple[pd.DataFrame, pd.DataFrame]]] = {"hourly": [], "daily": []}
    for lat, lon in cells:
        name = f"{lat:.2f}_{lon:.2f}"
        a = arco[(arco["cell_lat"] == lat) & (arco["cell_lon"] == lon)].set_index("time")
        a = a[list(cds.VARIABLES)]
        c = cds.read_cell(cds.cell_path(lat, lon), lat, lon).loc[a.index]
        days = pd.date_range(ARCO_START, periods=ARCO_DAYS, freq="D")
        pairs = {"hourly": (hourly_quantities(a.iloc[:-1]), hourly_quantities(c.iloc[:-1])),
                 "daily": (build.daily(a).loc[days].astype("float64"), build.daily(c).loc[days].astype("float64"))}
        for level, (ref, cand) in pairs.items():
            pooled[level].append((ref, cand))
            rows += differences(level, name, ref, cand)
    for level, parts in pooled.items():
        rows += differences(level, "all", pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts]))
    out = pd.DataFrame(rows)
    out.insert(0, "period", f"{ARCO_START} + {ARCO_DAYS} days")
    return common.write(out, "e01_arco_compare.csv")


def arco_verdict(table: pd.DataFrame) -> list[tuple[str, bool, str]]:
    pooled = table[table["cell"] == "all"]
    out = []
    t = pooled[pooled["variable"].isin(TEMPERATURE)]
    worst = float(t["mean_abs_difference"].max())
    out.append(("arco_temperature", len(t) > 0 and worst <= MAX_TEMPERATURE_MAD,
                f"largest mean absolute difference {worst:.4g} degC, limit {MAX_TEMPERATURE_MAD}"))
    w = pooled[pooled["variable"].isin(WIND)]
    worst = float(w["relative_mean_abs_difference"].max())
    out.append(("arco_wind", len(w) > 0 and worst <= MAX_WIND_RELATIVE_MAD,
                f"largest relative mean absolute difference {worst:.4g}, limit {MAX_WIND_RELATIVE_MAD}"))
    return out


# ---------------------------------------------------------------- table checks
def shape_checks(table: pd.DataFrame, fires: pd.DataFrame) -> list[tuple[str, bool, str]]:
    offsets = list(build.OFFSETS)
    columns = pq.read_schema(build.TARGET).names
    keys = pd.read_parquet(common.EVENTS, columns=["fire_event_key"])["fire_event_key"]
    merged = table.merge(fires[["fire_id", "date"]].rename(columns={"date": "start"}), on="fire_id", how="left")
    expected_date = merged["start"] + pd.to_timedelta(merged["offset"].astype("int64"), unit="D")
    per_fire = table.groupby("fire_id")["offset"].agg(["size", "nunique", "min", "max"])
    return [
        ("columns", columns == build.COLUMNS, ",".join(columns)),
        ("rows", len(table) == len(fires) * len(offsets), f"{len(table)} rows, {len(fires)} fires x {len(offsets)}"),
        ("no_duplicate_key", not table.duplicated(["fire_id", "offset"]).any(), "fire_id x offset"),
        ("same_fires", set(table["fire_id"]) == set(fires["fire_id"]),
         f"{table['fire_id'].nunique()} identifiers"),
        ("offsets", bool(((per_fire["size"] == len(offsets)) & (per_fire["nunique"] == len(offsets))
                          & (per_fire["min"] == offsets[0]) & (per_fire["max"] == offsets[-1])).all()),
         f"{offsets[0]} to {offsets[-1]} for every fire"),
        ("dates", bool((merged["date"] == expected_date).all()), "date = start date + offset"),
        ("ids_in_fact_fireevent", bool(table["fire_id"].isin(keys).all()), "fire_event_key"),
        ("spei3_constant_per_fire", bool((table.groupby("fire_id")["spei3"].nunique(dropna=False) == 1).all()),
         "one value per fire"),
    ]


def missing_report(table: pd.DataFrame) -> pd.DataFrame:
    variables = [*build.DAILY, "fwi", "spei3"]
    scopes = {"all_offsets": table, "offsets_to_J": table[table["offset"] <= 0], "J_only": table[table["offset"] == 0]}
    rows = []
    for scope, t in scopes.items():
        fires = t["fire_id"].nunique()
        for v in [*variables, "any_variable"]:
            absent = t[variables].isna().any(axis=1) if v == "any_variable" else t[v].isna()
            n_fires = t.loc[absent, "fire_id"].nunique()
            rows.append({"scope": scope, "variable": v, "rows": len(t), "missing_rows": int(absent.sum()),
                         "missing_share": float(absent.mean()), "fires": fires, "fires_with_missing": n_fires,
                         "complete_fires": fires - n_fires})
    return common.write(pd.DataFrame(rows), "e01_missing.csv")


def bounds_checks(table: pd.DataFrame) -> list[tuple[str, bool, str]]:
    rows, out = [], []
    for v, (low, high) in BOUNDS.items():
        x = table[v].dropna()
        outside = int(((x < low) | (x > high)).sum())
        rows.append({"variable": v, "min": float(x.min()), "max": float(x.max()), "lower_bound": low,
                     "upper_bound": high, "values": len(x), "outside": outside})
        out.append((f"bounds_{v}", len(x) > 0 and outside == 0, f"{outside} outside [{low}, {high}]"))
    for name, a, b in (("tmean_le_tmax", "tmean", "tmax"), ("wind_mean_le_max", "wind10_mean", "wind10_max")):
        bad = int((table[a] > table[b] + 1e-3).sum())
        out.append((name, bad == 0, f"{bad} rows with {a} above {b}"))
    below = float((table["gust_max"] < table["wind10_max"]).mean())
    # ERA5 gusts are a separate diagnostic: reported, with a loose ceiling against swapped columns
    out.append(("gust_mostly_ge_wind", below < 0.01, f"share of rows with gust_max below wind10_max {below:.2e}"))
    common.write(pd.DataFrame(rows), "e01_bounds.csv")
    return out


def recompute_weather(table: pd.DataFrame, fires: pd.DataFrame) -> tuple[str, bool, str]:
    """Daily values of a sample of cells recomputed with the repository's other daily reduction."""
    cells = cds.distinct_cells(fires)
    sample = [cells[k] for k in np.random.default_rng(1).choice(len(cells), SAMPLE_CELLS, replace=False)]
    names = {"tmax": "t2m_max", "tmean": "t2m_c", "rh_min": "rh_min", "wind10_mean": "wind_mean",
             "wind10_max": "wind", "precip_sum": "tp_mm"}
    worst = dict.fromkeys([*names, "gust_max"], 0.0)
    compared = 0
    for lat, lon in sample:
        h = cds.read_cell(cds.cell_path(lat, lon), lat, lon)
        ds = xr.Dataset.from_dataframe(h.rename_axis("time").astype("float64"))
        other = era5_daily.hourly_to_daily(ds).to_dataframe()
        gust = h["fg10"].set_axis(h.index - pd.Timedelta(hours=1)).resample("1D").max()
        ids = fires.loc[(fires["cell_lat"] == lat) & (fires["cell_lon"] == lon), "fire_id"]
        mine = table[table["fire_id"].isin(ids)]
        days = pd.DatetimeIndex(mine["date"])
        for v, source in [*names.items(), ("gust_max", None)]:
            ref = (gust if source is None else other[source]).reindex(days).to_numpy(dtype="float64")
            d = np.abs(mine[v].to_numpy(dtype="float64") - ref)
            worst[v] = max(worst[v], float(np.nanmax(d)))
        compared += len(mine)
    ok = max(worst.values()) <= 1e-3
    detail = f"{compared} rows of {len(sample)} cells, largest difference {max(worst.values()):.2e}"
    return "weather_recomputed", ok, detail


def recompute_spei(table: pd.DataFrame, fires: pd.DataFrame) -> tuple[str, bool, str]:
    """SPEI-3 of a sample of fires against src/features/daily.spei_daily, in small batches: that function
    returns every point on every date, which grows too slow beyond a few fires."""
    sample = fires.sample(SPEI_BATCHES * SPEI_BATCH, random_state=2).reset_index(drop=True)
    files = sorted(build.EDO_DIR.glob("sem03_m_edo_*.nc"))
    parts = []
    for k in range(SPEI_BATCHES):
        batch = sample.iloc[k * SPEI_BATCH:(k + 1) * SPEI_BATCH]
        cells = pd.DataFrame({"cell": batch["fire_id"], "lat": batch["lat"], "lon": batch["lon"]})
        ref = spei_daily(files, cells, pd.DatetimeIndex(np.unique(batch["date"].to_numpy())))
        parts.append(batch[["fire_id", "date"]].merge(ref.rename(columns={"cell": "fire_id"}), on=["fire_id", "date"]))
    ref = pd.concat(parts, ignore_index=True)
    ref.loc[ref["spei3"].abs() > build.SPEI_LIMIT, "spei3"] = np.nan
    mine = table[table["offset"] == 0].set_index("fire_id").loc[ref["fire_id"], "spei3"].to_numpy()
    other = ref["spei3"].to_numpy()
    same_missing = bool((np.isnan(mine) == np.isnan(other)).all())
    worst = float(np.nanmax(np.abs(mine - other)))
    return ("spei_recomputed", len(ref) == len(sample) and same_missing and worst <= 1e-5,
            f"{len(ref)} fires, largest difference {worst:.2e}, same missing {same_missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arco", action="store_true", help="redo the ARCO-ERA5 comparison before the checks")
    parser.add_argument("--arco-only", action="store_true", help="run the ARCO-ERA5 comparison alone")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    compare_path = common.OUT / "e01_arco_compare.csv"
    if args.arco or args.arco_only:
        compare_arco()
    if args.arco_only:
        results = arco_verdict(pd.read_csv(compare_path))
    else:
        if not build.TARGET.exists():
            raise SystemExit(f"{build.TARGET} is missing: run e01_weather_build.py first")
        fires = cds.fires()
        table = pd.read_parquet(build.TARGET)
        results = shape_checks(table, fires)
        missing_report(table)
        results += bounds_checks(table)
        results.append(recompute_weather(table, fires))
        results.append(recompute_spei(table, fires))
        # ERA5 has no gap on land or sea: any missing weather value is an extraction fault
        gaps = int(table[build.DAILY].isna().sum().sum())
        results.append(("weather_complete", gaps == 0, f"{gaps} missing weather values"))
        if compare_path.exists():
            results += arco_verdict(pd.read_csv(compare_path))
        else:
            results.append(("arco_comparison", False, "out/e01_arco_compare.csv is missing: run with --arco"))
    report = pd.DataFrame(results, columns=["check", "passed", "detail"])
    common.write(report, "e01_arco_gate.csv" if args.arco_only else "e01_checks.csv")
    failed = report.loc[~report["passed"], "check"].tolist()
    if failed:
        raise SystemExit(f"failed checks: {', '.join(failed)}")
    print(f"all {len(report)} checks passed")


if __name__ == "__main__":
    main()
