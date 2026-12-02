"""Sensitivity S4, step 1: the fires and the VIIRS start positions (section 10 of the protocol).

Spain, Portugal and Greece, test years of the rolling folds (2021-2023), fires with a VIIRS S-NPP
detection within 500 m of the final perimeter and within 5 days of `FIREDATE`. The position is the
mean of the detections of the first detected day (the rule of f03_start.py). No target is read:
the table holds identifiers, dates, centroids and positions.

    uv run python notebooks/escalation/m12_viirs_positions.py
"""

from __future__ import annotations

import common
import f03_start as start
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

COUNTRIES = ("ES", "PT", "GR")
YEARS = (2021, 2022, 2023)
TARGET = common.OUT / "s4_positions.csv"
ERA5_STEP = 0.25


def metres(lon, lat) -> np.ndarray:
    return shapely.get_coordinates(gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326")
                                   .to_crs(common.METRIC_CRS).values)


def positions() -> pd.DataFrame:
    pop = common.population(common.load_perimeters(), years=YEARS)
    pop = pop[pop["country_key"].isin(COUNTRIES)].reset_index(drop=True)
    hot = start.load_viirs().to_crs(common.METRIC_CRS)
    shapes = gpd.GeoDataFrame(
        {"date": pop["date"]},
        geometry=shapely.buffer(shapely.make_valid(pop.geometry.to_crs(common.METRIC_CRS).values), start.BUFFER_M),
        crs=common.METRIC_CRS)
    hit = gpd.sjoin(hot, shapes, predicate="within")
    hit["offset"] = (hit["day"] - hit["date"]).dt.days
    hit = hit[hit["offset"].abs() <= start.WINDOW_DAYS]
    first = hit.groupby("index_right")["offset"].min().rename("first_offset")
    hit = hit.merge(first, left_on="index_right", right_index=True)
    mean = hit[hit["offset"] == hit["first_offset"]].groupby("index_right").agg(
        lon_viirs=("longitude", "mean"), lat_viirs=("latitude", "mean"), detections=("longitude", "size"))
    chosen = pop.loc[mean.index]
    out = pd.DataFrame({
        "fire_id": "EFFIS_" + chosen["id"].astype(str), "date": chosen["date"], "year": chosen["year"].astype(int),
        "country_key": chosen["country_key"], "lon": chosen["lon"].astype(float), "lat": chosen["lat"].astype(float),
    }).join(mean).join(first)
    out["distance_km"] = np.hypot(*(metres(out["lon_viirs"], out["lat_viirs"]) - metres(out["lon"], out["lat"])).T) / 1000
    for step, name in ((ERA5_STEP, "era5_cell_changed"), (common.FWI_STEP, "fwi_cell_changed")):
        same = (np.round(out["lon"] / step) == np.round(out["lon_viirs"] / step)) & (
            np.round(out["lat"] / step) == np.round(out["lat_viirs"] / step))
        out[name] = ~same
    return out.sort_values(["date", "fire_id"]).reset_index(drop=True)


def main() -> None:
    table = positions()
    table.to_csv(TARGET, index=False, lineterminator="\n", float_format="%.6f")
    print(f"{TARGET}: {len(table)} fires")
    print(table.groupby(["year", "country_key"]).size().unstack(fill_value=0))
    print(table[["distance_km"]].describe().T.to_string())
    print(f"ERA5 cell changed: {int(table['era5_cell_changed'].sum())}; "
          f"FWI cell changed: {int(table['fwi_cell_changed'].sum())}")


if __name__ == "__main__":
    main()
