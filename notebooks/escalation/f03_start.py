"""Q3, start date and start position: reliability of FIREDATE, duplicates and merged
events, perimeter size against the weather grid, and the centroid compared with
the first VIIRS detections (Spain, Portugal, Greece, 2019-2023).

Every distribution is a marginal over a whole set of fires; none is split by
final area or by target. The 2024-2025 holdout appears in counts only.

    uv run python notebooks/escalation/f03_start.py
"""

from __future__ import annotations

import warnings

import common
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

QS = [0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0]
QNAMES = ["min", "p1", "p10", "p50", "p90", "p99", "max"]
DANGER_CLASSES = [5.2, 11.2, 21.3, 38.0, 50.0]  # EFFIS FWI class bounds
WINDOW_DAYS = 5
BUFFER_M = 500.0


def quantile_row(values, label: str, **extra) -> dict:
    v = pd.Series(values, dtype="float64").dropna()
    return {"quantity": label, **extra, "n": len(v), **dict(zip(QNAMES, v.quantile(QS), strict=True))}


def hours(df: pd.DataFrame) -> None:
    has_time = df["fire_ts"] != df["date"]
    t = pd.DataFrame({"year": df["year"], "with_time": has_time}).groupby("year")["with_time"].agg(n="size", with_time="sum")
    t["share_with_time"] = t["with_time"] / t["n"]
    common.write(t.reset_index(), "f03_firedate_time_presence.csv")
    timed = has_time & df["year"].between(2020, max(common.OPEN_YEARS))
    h = df.loc[timed, "fire_ts"].dt.hour.value_counts().sort_index().rename_axis("hour").rename("n").reset_index()
    h["share"] = h["n"] / h["n"].sum()
    h["cumulative_share"] = h["share"].cumsum()
    common.write(h, "f03_firedate_hour_2020_2023.csv")


def update_and_duration(df: pd.DataFrame) -> None:
    lag = (df["update_ts"].dt.normalize() - df["date"]).dt.days
    dur = (df["final_ts"].dt.normalize() - df["date"]).dt.days
    t = pd.DataFrame({
        "year": df["year"],
        "update_before_firedate": lag < 0,
        "update_in_a_later_year": df["update_ts"].dt.year > df["year"],
        "final_before_firedate": dur < 0,
        "final_same_day": dur == 0,
        "final_1_2_days": dur.between(1, 2),
        "final_3_6_days": dur.between(3, 6),
        "final_7_days_or_more": dur >= 7,
    })
    g = t.groupby("year")
    out = g.sum().astype(int)
    out.insert(0, "n", g.size())
    common.write(out.reset_index(), "f03_dates_counts.csv")
    rows = [quantile_row(lag[df["year"] == y], "lastupdate_minus_firedate_days", year=y) for y in common.OPEN_YEARS]
    common.write(pd.DataFrame(rows), "f03_lastupdate_lag.csv")


def duplicates(df: gpd.GeoDataFrame, pop: gpd.GeoDataFrame) -> None:
    n_raw = pd.read_csv(common.OUT / "f01_reconcile.csv").set_index("check")["value"]
    wkb = pd.Series(shapely.to_wkb(df.geometry.values), index=df.index)
    rows = [
        ("duplicated ids in the raw pages (dropped)", int(n_raw["raw features in the GeoJSON pages"] - n_raw["unique ids"])),
        ("ids sharing date and exact geometry with an earlier id",
         int(pd.DataFrame({"d": df["date"], "g": wkb}).duplicated().sum())),
        ("ids sharing the exact geometry with an earlier id, any date", int(wkb.duplicated().sum())),
        ("ids sharing country, date, area and centroid rounded to 0.001 deg",
         int(pd.DataFrame({"c": df["country_key"], "d": df["date"], "a": df["area_ha"],
                           "x": df["lon"].round(3), "y": df["lat"].round(3)}).duplicated().sum())),
        ("candidate population, all full years", len(pop)),
    ]
    metric = gpd.GeoDataFrame({"date": pop["date"]}, geometry=pop.geometry.to_crs(common.METRIC_CRS))
    metric["geometry"] = shapely.make_valid(metric.geometry.values)
    pairs = gpd.sjoin(metric, metric, predicate="intersects")
    pairs = pairs[pairs.index < pairs["index_right"]]
    gap = (pairs["date_right"] - pairs["date_left"]).dt.days.abs()
    for days in (0, 3, 10):
        sub = pairs[gap <= days]
        ids = np.union1d(sub.index.to_numpy(), sub["index_right"].to_numpy())
        rows.append((f"population fires whose perimeter intersects another within {days} days", len(ids)))
    centres = metric.set_geometry(metric.geometry.centroid)
    near = gpd.sjoin(centres, centres.set_geometry(centres.geometry.buffer(5_000)), predicate="within")
    near = near[near.index != near["index_right"]]
    gap = (near["date_right"] - near["date_left"]).dt.days.abs()
    for days in (0, 1, 3):
        rows.append((f"population fires with another centroid within 5 km and {days} days",
                     int(near[gap <= days].index.nunique())))
    common.write(pd.DataFrame(rows, columns=["check", "value"]), "f03_duplicates.csv")


def multipart(pop: gpd.GeoDataFrame) -> None:
    parts = shapely.get_num_geometries(pop.geometry.values)
    t = pd.DataFrame({"year": pop["year"], "n_parts": pd.cut(parts, [0, 1, 2, 5, np.inf], labels=["1", "2", "3_5", "6_plus"])})
    common.write(pd.crosstab(t["year"], t["n_parts"]).reset_index(), "f03_multipart_counts.csv")


def vertices(geoms) -> tuple[np.ndarray, np.ndarray]:
    """All vertex coordinates and the position of the geometry each belongs to."""
    return shapely.get_coordinates(geoms, return_index=True)


def geometry_against_grid(pop: gpd.GeoDataFrame) -> None:
    """Spread of each final perimeter around its centroid, and the grid cells it touches."""
    open_pop = pop[pop["year"].isin(common.OPEN_YEARS)].reset_index(drop=True)
    metric = open_pop.geometry.to_crs(common.METRIC_CRS)
    centres = shapely.get_coordinates(gpd.GeoSeries(gpd.points_from_xy(open_pop["lon"], open_pop["lat"]),
                                                    crs="EPSG:4326").to_crs(common.METRIC_CRS).values)
    xy, who = vertices(metric.values)
    dist = np.hypot(*(xy - centres[who]).T) / 1000.0
    far = pd.Series(dist).groupby(who).max().to_numpy()
    rows = [quantile_row(far, "max_distance_centroid_to_vertex_km"),
            quantile_row(np.sqrt(shapely.area(metric.values) / np.pi) / 1000.0, "equivalent_radius_km")]
    common.write(pd.DataFrame(rows), "f03_perimeter_extent_km.csv")

    lonlat, who = vertices(open_pop.geometry.values)
    valid = shapely.is_valid(open_pop.geometry.values)
    inside = shapely.contains_xy(shapely.make_valid(open_pop.geometry.values),
                                 open_pop["lon"].to_numpy(), open_pop["lat"].to_numpy())
    shares = [("share of invalid perimeter geometries (repaired for point tests)", float(1 - valid.mean())),
              ("share of centroids outside their own perimeter", float(1 - inside.mean())),
              ("share with a vertex more than 5 km from the centroid", float((far > 5).mean())),
              ("share with a vertex more than 10 km from the centroid", float((far > 10).mean()))]
    for step in (0.5, 0.25):
        cells = pd.DataFrame({"who": who, "i": np.round(lonlat[:, 1] / step), "j": np.round(lonlat[:, 0] / step)})
        n_cells = cells.drop_duplicates().groupby("who").size()
        shares.append((f"share of perimeters whose vertices fall in 2 or more cells of {step} deg", float((n_cells > 1).mean())))
        shares.append((f"share of perimeters whose vertices fall in 3 or more cells of {step} deg", float((n_cells > 2).mean())))
    common.write(pd.DataFrame(shares, columns=["measure", "value"]).assign(n=len(open_pop)), "f03_perimeter_grid_shares.csv")

    # FWI on the start day: centroid cell against every cell the perimeter touches
    fwi = common.Fwi()
    i, j, _ = common.fwi_indices(lonlat[:, 0], lonlat[:, 1])
    cells = pd.DataFrame({"who": who, "i": i, "j": j}).drop_duplicates()
    dates = open_pop["date"].to_numpy()
    at_vertex, _ = fwi.values(pd.Series(dates[cells["who"]]), cells["i"].to_numpy(), cells["j"].to_numpy())
    ci, cj, _ = common.fwi_indices(open_pop["lon"], open_pop["lat"])
    at_centre, _ = fwi.values(open_pop["date"], ci, cj)
    cells["diff"] = np.abs(at_vertex - at_centre[cells["who"]])
    cells["class_change"] = (np.digitize(at_vertex, DANGER_CLASSES) != np.digitize(at_centre[cells["who"]], DANGER_CLASSES)) & np.isfinite(at_vertex)
    ok = np.isfinite(at_centre)
    worst = cells.groupby("who")["diff"].max().reindex(range(len(open_pop)))[ok]
    changed = cells.groupby("who")["class_change"].max().reindex(range(len(open_pop)))[ok].astype(bool)
    rows = [quantile_row(worst, "max_abs_fwi_difference_centroid_cell_vs_perimeter_cells")]
    rows[0] |= {"share_diff_over_5": float((worst > 5).mean()), "share_danger_class_differs": float(changed.mean())}
    common.write(pd.DataFrame(rows), "f03_fwi_perimeter_mismatch.csv")


def load_viirs() -> gpd.GeoDataFrame:
    files = sorted((common.SPIKE_RAW / "viirs").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no VIIRS files in {common.SPIKE_RAW / 'viirs'}: set WILDFIRE_SPIKE_RAW")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        v = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    v = v[(v["type"] == 0) & (v["confidence"] != "l")].drop_duplicates(["latitude", "longitude", "acq_date", "acq_time"])
    v["day"] = pd.to_datetime(v["acq_date"])
    return gpd.GeoDataFrame(v[["day", "latitude", "longitude"]],
                            geometry=gpd.points_from_xy(v["longitude"], v["latitude"]), crs="EPSG:4326")


def viirs_check(pop: gpd.GeoDataFrame) -> None:
    """First VIIRS detection inside each final perimeter, against FIREDATE and the centroid."""
    sub = pop[pop["country_key"].isin(["ES", "PT", "GR"]) & pop["year"].between(2019, 2023)].reset_index(drop=True)
    hot = load_viirs().to_crs(common.METRIC_CRS)
    shapes = gpd.GeoDataFrame({"date": sub["date"]},
                              geometry=shapely.buffer(shapely.make_valid(sub.geometry.to_crs(common.METRIC_CRS).values), BUFFER_M),
                              crs=common.METRIC_CRS)
    m = gpd.sjoin(hot, shapes, predicate="within")
    m["offset"] = (m["day"] - m["date"]).dt.days
    m = m[m["offset"].abs() <= WINDOW_DAYS]
    first = m.groupby("index_right")["offset"].min()
    counts = first.value_counts().sort_index().rename_axis("first_detection_offset_days").rename("n").reset_index()
    counts["first_detection_offset_days"] = counts["first_detection_offset_days"].astype(str)
    counts.loc[len(counts)] = ["none_in_window", len(sub) - len(first)]
    counts["share"] = counts["n"] / len(sub)
    common.write(counts, "f03_viirs_date_offset.csv")

    m = m.merge(first.rename("first"), left_on="index_right", right_index=True)
    start = m[m["offset"] == m["first"]].groupby("index_right")[["latitude", "longitude"]].mean()
    c = sub.loc[start.index]
    to_metric = lambda x, y: shapely.get_coordinates(  # noqa: E731
        gpd.GeoSeries(gpd.points_from_xy(x, y), crs="EPSG:4326").to_crs(common.METRIC_CRS).values)
    dist = np.hypot(*(to_metric(start["longitude"], start["latitude"]) - to_metric(c["lon"], c["lat"])).T) / 1000.0
    common.write(pd.DataFrame([quantile_row(dist, "km_first_day_detections_to_final_centroid")]),
                 "f03_viirs_start_to_centroid_km.csv")

    fwi = common.Fwi()
    rows = []
    for step in (0.5, 0.25):
        same = (np.round(start["longitude"].to_numpy() / step) == np.round(c["lon"].to_numpy() / step)) & (
            np.round(start["latitude"].to_numpy() / step) == np.round(c["lat"].to_numpy() / step))
        rows.append((f"share where the first detections and the centroid fall in different {step} deg cells", float(1 - same.mean())))
    for lim in (1, 2, 5, 10):
        rows.append((f"share with first detections more than {lim} km from the centroid", float((dist > lim).mean())))
    a, _ = fwi.values(c["date"], *common.fwi_indices(c["lon"], c["lat"])[:2])
    b, _ = fwi.values(c["date"], *common.fwi_indices(start["longitude"], start["latitude"])[:2])
    d = np.abs(a - b)[np.isfinite(a) & np.isfinite(b)]
    rows.append(("share where FWI of day J differs by more than 5 between the two positions", float((d > 5).mean())))
    t = pd.DataFrame(rows, columns=["measure", "value"]).assign(n_fires_with_detection=len(start), n_fires=len(sub))
    common.write(t, "f03_viirs_position_shares.csv")


def main() -> None:
    df = common.load_perimeters()
    pop = common.population(df, years=common.ALL_YEARS)
    hours(df)
    update_and_duration(df)
    duplicates(df, pop)
    multipart(pop)
    geometry_against_grid(pop)
    viirs_check(pop)


if __name__ == "__main__":
    main()
