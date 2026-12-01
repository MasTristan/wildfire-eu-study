"""Check static.parquet and the code that builds it. Exits with an error on the
first failed rule.

    uv run python notebooks/escalation/e02_static_check.py   # after e02_static_build.py

Value summaries are written for 2018-2023 only; 2024-2025 appear as counts.
"""

from __future__ import annotations

import common
import e02_static_build as build
import e02_static_download as dl
import numpy as np
import pandas as pd

EXPECTED_FIRES = 21_909
# physical limits of a 5 km disk in the study area
BOUNDS = {
    "elev_mean": (-450, 5000), "elev_std": (0, 1500), "slope_mean": (0, 60),
    "pop_sum": (0, 2_500_000), "road_density": (0, 30_000),
    **{name: (0, 1) for name in build.LC_CLASSES},
}
# places whose surroundings are known, to catch a swapped axis, layer or projection
PLACES = pd.DataFrame(
    [("madrid", 2019, -3.7038, 40.4168), ("mont_blanc", 2019, 6.8652, 45.8326),
     ("landes_forest", 2019, -0.80, 44.20), ("po_delta_farmland", 2019, 11.90, 44.80),
     ("open_sea", 2019, 5.00, 39.50), ("tile_corner", 2019, -4.0, 41.0)],
    columns=["fire_id", "year", "lon", "lat"])


def require(condition: bool, rule: str) -> None:
    if not condition:
        raise SystemExit(f"FAILED: {rule}")
    print(f"ok: {rule}")


def check_places() -> None:
    table, _ = build.build(PLACES)
    t = table.set_index("fire_id")
    common.write(t.drop(columns=["lc_vintage", "pop_epoch"]).reset_index(), "e02_reference_places.csv")
    require(t.at["madrid", "lc_artificial"] > 0.7 and t.at["madrid", "pop_sum"] > 500_000,
            "central Madrid is built up and densely populated")
    require(t.at["mont_blanc", "elev_mean"] > 2500 and t.at["mont_blanc", "slope_mean"] > 20,
            "the Mont Blanc disk is high and steep")
    # clear cuts and replanted stands of the pine forest are mapped as transitional woodland
    landes = t.loc["landes_forest"]
    require(landes["lc_conifer"] > 0.2 and landes["lc_conifer"] + landes["lc_transitional"] > 0.6
            and landes["slope_mean"] < 3, "the Landes disk is flat pine forestry")
    require(t.at["po_delta_farmland", "lc_agri"] > 0.7 and t.at["po_delta_farmland", "elev_mean"] < 20,
            "the eastern Po plain disk is low farmland")
    require(t.loc["open_sea", [*build.LC_CLASSES, *build.RELIEF]].isna().all() and t.at["open_sea", "pop_sum"] == 0,
            "an open sea disk has no land cover, no relief and nobody")


def check_dem_sampler() -> None:
    """Bilinear sampling returns the stored value at pixel centres, across tile edges too."""
    import rasterio

    dem = build.Dem()
    lat, lon = 40, -4
    with rasterio.open(dem.paths[dl.tile_name(lat, lon)]) as ds:
        a = ds.read(1)
    h, w = a.shape
    i, j = np.array([0, 5, h - 1, h - 1]), np.array([0, 7, w - 1, 3])
    got = dem.sample(lon + j / w, lat + 1 - i / h)
    require(np.allclose(got, a[i, j], atol=1e-3), "DEM sampling matches the tile at pixel centres")
    # across the eastern edge the value goes from the last pixel of the tile to the first of the next
    with rasterio.open(dem.paths[dl.tile_name(lat, lon + 1)]) as ds:
        east = ds.read(1)
    mid = dem.sample(np.array([lon + (w - 0.5) / w]), np.array([lat + 1 - 100 / h]))[0]
    require(np.isclose(mid, (a[100, w - 1] + east[100, 0]) / 2, atol=1e-3), "DEM sampling is continuous across tiles")


def main() -> None:
    fires = dl.fires()
    table = pd.read_parquet(build.OUTPUT)
    require(list(table.columns) == build.COLUMNS, "columns are exactly the expected ones")
    require(len(table) == len(fires) == EXPECTED_FIRES, f"{EXPECTED_FIRES} rows, one per fire of the population")
    require(not table["fire_id"].duplicated().any() and set(table["fire_id"]) == set(fires["fire_id"]),
            "fire_id is unique and equal to the population")
    table = table.merge(fires[["fire_id", "year"]], on="fire_id", validate="one_to_one")

    lc = table[list(build.LC_CLASSES)]
    absent = lc.isna()
    require(bool((absent.all(axis=1) | ~absent.any(axis=1)).all()), "land cover shares are all present or all missing")
    total = lc[~absent.any(axis=1)].sum(axis=1)
    require(bool((np.abs(total - 1) <= 1e-6).all()), "land cover shares sum to 1 over land (tolerance 1e-6)")
    for name, (low, high) in BOUNDS.items():
        v = table[name].dropna()
        require(bool(np.isfinite(v).all() and v.between(low, high + 1e-9).all()), f"{name} within [{low}, {high}]")
    require(bool((table["lc_vintage"] < table["year"]).all()), "land cover layer strictly older than the fire year")
    require(bool(table["lc_vintage"].eq(np.where(table["year"] == 2018, 2012, 2018)).all()),
            "2012 layer for 2018 fires, 2018 layer afterwards")
    require(bool(table["pop_epoch"].eq(np.where(table["year"] < 2020, 2015, 2020)).all()),
            "population epoch 2015 before 2020, 2020 from 2020 on")

    variables = [c for c in build.COLUMNS if c != "fire_id"]
    early, late = table[table["year"].isin(common.OPEN_YEARS)], table[table["year"].isin(common.HOLDOUT_YEARS)]
    missing = pd.DataFrame({
        "variable": variables,
        "missing_2018_2023": [int(early[c].isna().sum()) for c in variables],
        "share_2018_2023": [float(early[c].isna().mean()) for c in variables],
        "missing_2024_2025": [int(late[c].isna().sum()) for c in variables],
        "share_2024_2025": [float(late[c].isna().mean()) for c in variables],
    })
    common.write(missing, "e02_missing.csv")
    require(bool((missing["share_2018_2023"] <= 0.2).all()), "no variable missing on more than 20 % of 2018-2023")
    summary = early[list(BOUNDS)].agg(["min", "median", "max"]).T.rename_axis("variable").reset_index()
    summary["low_bound"] = [BOUNDS[v][0] for v in summary["variable"]]
    summary["high_bound"] = [BOUNDS[v][1] for v in summary["variable"]]
    common.write(summary, "e02_bounds_2018_2023.csv")

    check_dem_sampler()
    check_places()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
