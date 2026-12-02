"""Sensitivity S4, step 2: the explanatory variables of the S4 fires at their VIIRS start position.

Same sources and same code as the delivered tables, applied to another point:
- weather: the ERA5 point series of e01_weather_cds.py, 0.25 degree cell nearest to the position.
  A cell already on disk is read from there; the others (the position left the cell of the
  centroid) are requested from the same CDS dataset and kept in a separate folder, so that the
  delivered folder and its manifest stay as they are;
- FWI and SPEI-3: the readers of e01_weather_build.py and the substitution of section 4;
- relief, land cover, population, roads: e02_static_build.build on the position;
- `pays`: Natural Earth at the position.

The frame written has the columns of the assembled frame for the S4 fires and no target.

    uv run python notebooks/escalation/m13_viirs_features.py download
    uv run python notebooks/escalation/m13_viirs_features.py features
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import common
import e01_weather_build as build
import e01_weather_cds as cds
import e02_static_build as static_build
import m00_spec as spec
import m01_features as features
import numpy as np
import pandas as pd

POSITIONS = common.OUT / "s4_positions.csv"
MAIN_RAW = cds.RAW_DIR
EXTRA_RAW = common.lake.BRONZE / "escalation" / "era5_ts_s4"
FRAME = common.lake.INTERIM / "escalation" / "s4" / "features_viirs.parquet"


def positions() -> pd.DataFrame:
    table = pd.read_csv(POSITIONS, parse_dates=["date"])
    out = pd.DataFrame({"fire_id": table["fire_id"], "date": table["date"], "year": table["year"],
                        "country_key": table["country_key"], "group": "", "lon": table["lon_viirs"],
                        "lat": table["lat_viirs"]})
    out["cell_lat"] = np.round(out["lat"] / cds.CELL_STEP) * cds.CELL_STEP
    out["cell_lon"] = np.round(out["lon"] / cds.CELL_STEP) * cds.CELL_STEP + 0.0
    return out


def locate(lat: float, lon: float) -> Path:
    name = cds.cell_path(lat, lon).name
    main = MAIN_RAW / name
    return main if main.exists() else EXTRA_RAW / name


def missing_cells(table: pd.DataFrame) -> list[tuple[float, float]]:
    return [c for c in cds.distinct_cells(table) if not (MAIN_RAW / cds.cell_path(*c).name).exists()]


def download(workers: int) -> int:
    EXTRA_RAW.mkdir(parents=True, exist_ok=True)
    cds.RAW_DIR, cds.FAILURES = EXTRA_RAW, EXTRA_RAW / "failures.csv"
    table = positions()
    cells = cds.distinct_cells(table)
    todo = [c for c in missing_cells(table) if not cds.is_done(c)]
    print(f"{len(cells)} cells, {len(cells) - len(missing_cells(table))} in the delivered folder, "
          f"{len(todo)} to fetch", flush=True)
    for _attempt in range(3):
        if not todo:
            break
        _, todo, workers = cds.run(todo, workers, step_down=True)
    return 1 if todo else 0


def weather(rows: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for (lat, lon), group in rows.groupby(["cell_lat", "cell_lon"]):
        values = build.daily(cds.read_cell(locate(lat, lon), lat, lon))
        picked = values.reindex(pd.DatetimeIndex(group["date"]))
        picked.index = group.index
        parts.append(picked)
    return pd.concat(parts).sort_index()


def build_frame() -> pd.DataFrame:
    fires = positions()
    fires["spei3"] = build.spei3_values(fires)
    rows = build.long_table(fires)
    out = rows[["fire_id", "offset", "date"]].join(weather(rows))
    out["fwi"] = build.fwi_values(rows)
    out["spei3"] = rows["spei3"]
    floats = [*build.DAILY, "fwi", "spei3"]
    out = out[build.COLUMNS].sort_values(["fire_id", "offset"]).reset_index(drop=True)
    out[floats] = out[floats].astype("float32")

    daily = features.pivot_weather(out, fires)
    features.check_spei(daily[spec.SPEI], fires, features.spei3_files_reader())
    daily, substitution = features.substitute_fwi(daily, fires, features.fwi_day_reader())
    print(f"FWI substitution: {substitution}")
    table, coverage = static_build.build(fires[["fire_id", "year", "lon", "lat"]], progress=True)
    fixed = features.static_features(table, fires)
    frame = fires[["fire_id", "date", "year", "country_key", "lon", "lat"]].copy()
    frame[spec.MONTH] = frame["date"].dt.month.astype("int64")
    polygons = features.natural_earth_polygons()
    frame[spec.COUNTRY] = features.country_codes(features.assign_countries(frame["lon"], frame["lat"], polygons))
    return frame.join(daily, on="fire_id").join(fixed, on="fire_id")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("download", "features"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.command == "download":
        sys.exit(download(args.workers))
    frame = build_frame()
    FRAME.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(FRAME, index=False)
    print(f"{FRAME}: {len(frame)} rows, {frame.shape[1]} columns")


if __name__ == "__main__":
    main()
