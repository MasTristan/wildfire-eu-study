"""Assemble the feature table of the escalation question, one row per fire of the population.

Inputs, joined by `fire_id` (= `"EFFIS_" + id` of the perimeter):
- the population of common.population() (identifiers, dates, centroids);
- static.parquet (e02) and weather_daily.parquet (e01), read from
  WILDFIRE_ESCALATION_CACHE when set, else from <WILDFIRE_INTERIM>/escalation;
- Natural Earth polygons (model variable `pays`) and the daily FWI files (neighbour
  substitution of section 4, and the SPEI-3 files for check C3).

The assembled frame never holds a burnt area. The target columns are added by
`population_frame`, which leaves 2024-2025 empty unless the single pass asks for
them with its token. Checks C1 to C4 of section 13 live here.

    uv run python notebooks/escalation/m01_features.py
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import common
import m00_spec as spec
import m05_holdout as holdout
import numpy as np
import pandas as pd
from m00_spec import CheckFailed, require

from src.ingest import geo_ref

WEATHER_KEYS = ("fire_id", "offset", "date")
FwiDay = Callable[[pd.Timestamp], "np.ndarray | None"]
SpeiAt = Callable[[pd.DatetimeIndex, np.ndarray, np.ndarray], np.ndarray]


def tables_dir() -> Path:
    """Folder of static.parquet and weather_daily.parquet."""
    if os.getenv("WILDFIRE_ESCALATION_CACHE"):
        return common.CACHE
    return common.lake.INTERIM / "escalation"


@dataclass
class Assembly:
    frame: pd.DataFrame
    absences: dict[str, str] = field(default_factory=dict)  # column -> reason
    pp_available: bool = True
    fwi_substitution: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------- population and target
def population_frame(perimeters: pd.DataFrame, token: holdout.Token | None = None) -> pd.DataFrame:
    """Population rows with the target; the burnt area of 2024-2025 is read only with the token."""
    pop = common.population(perimeters)
    out = pd.DataFrame({
        "fire_id": "EFFIS_" + pop["id"].astype(str), "date": pop["date"], "year": pop["year"].astype("int64"),
        "group": pop["group"], "country_key": pop["country_key"],
        "lon": pop["lon"].astype("float64"), "lat": pop["lat"].astype("float64"),
    })
    readable = ~out["year"].isin(common.HOLDOUT_YEARS) | (token is not None)
    area = pop["area_ha"].astype("float64").where(readable.to_numpy())
    for name, hectares in spec.TARGET_HA.items():
        out[name] = (area >= hectares).astype("float64").where(area.notna()).to_numpy()
    # a fixed row order, so that seeded row sampling gives the same models everywhere
    return out.sort_values(["date", "fire_id"]).reset_index(drop=True)


def load_population(token: holdout.Token | None = None) -> pd.DataFrame:
    return population_frame(common.load_perimeters(), token)


def check_counts(population: pd.DataFrame, periods: Iterable[str] = ("train", "valid"),
                 expected: dict = spec.EXPECTED_COUNTS, size: int = spec.POPULATION_SIZE) -> None:
    """C4: population size, fires per period and positives wherever the target is readable."""
    require(len(population) == size, f"C4: {len(population)} fires in the population, expected {size}")
    require(not population["fire_id"].duplicated().any(), "C4: duplicated fire_id in the population")
    for period, want in expected.items():
        rows = population[population["year"].isin(want["years"])]
        require(len(rows) == want["fires"], f"C4: {len(rows)} fires in {period}, expected {want['fires']}")
        if period not in periods:
            continue
        for target in spec.TARGET_HA:
            require(bool(rows[target].notna().all()), f"C4: unreadable {target} in {period}")
            got = int(rows[target].sum())
            require(got == want[target], f"C4: {got} positives for {target} in {period}, expected {want[target]}")


def check_bijection(ids: pd.Series, population_ids: pd.Series, label: str) -> None:
    """C4: one table row per fire of the population, no more and no less."""
    require(not ids.duplicated().any(), f"C4: duplicated fire_id in {label}")
    have, want = set(ids), set(population_ids)
    require(have == want, f"C4: {label} misses {len(want - have)} fires and has {len(have - want)} extra ones")


# ---------------------------------------------------------------- weather (C2)
def pivot_weather(weather: pd.DataFrame, fires: pd.DataFrame) -> pd.DataFrame:
    """Long table (fire_id, offset) to one row per fire, one column per variable and day, indexed by fire_id."""
    absent_keys = [c for c in WEATHER_KEYS if c not in weather.columns]
    require(not absent_keys, f"C2: weather table without the columns {absent_keys}")
    check_bijection(weather["fire_id"].drop_duplicates(), fires["fire_id"], "the weather table")
    require(not weather.duplicated(["fire_id", "offset"]).any(), "C2: duplicated fire_id x offset in the weather table")
    offsets = sorted(int(o) for o in weather["offset"].unique())
    allowed = (*spec.UP_TO_J, *spec.LEAD)
    require(set(offsets) <= set(allowed), f"C2: unexpected offsets {sorted(set(offsets) - set(allowed))}")
    per_fire = weather.groupby("fire_id")["offset"].size()
    require(bool((per_fire == len(offsets)).all()), "C2: some fires lack rows for some days: complete the extraction")
    start = weather["fire_id"].map(fires.set_index("fire_id")["date"])
    expected = start + pd.to_timedelta(weather["offset"].astype("int64"), unit="D")
    require(bool((weather["date"] == expected).all()), "C2: a weather row is not dated J + offset")

    variables = [v for v in (*spec.WEATHER, spec.FWI) if v in weather.columns]
    parts: dict[str, pd.Series] = {}
    indexed = weather.set_index("fire_id")
    for offset in offsets:
        day = indexed[indexed["offset"] == offset]
        for variable in variables:
            parts[spec.column(variable, offset)] = day[variable].astype("float64")
    if spec.SPEI in weather.columns:
        require(bool((weather.groupby("fire_id")[spec.SPEI].nunique(dropna=False) == 1).all()),
                "C2: SPEI-3 is not constant per fire")
        parts[spec.SPEI] = indexed.loc[~indexed.index.duplicated(), spec.SPEI].astype("float64")
    return pd.DataFrame(parts).reindex(fires["fire_id"].to_numpy()).rename_axis("fire_id")


# ---------------------------------------------------------------- FWI substitution (section 4)
def fwi_grid() -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude of every point of the 0.5 degree FWI grid (105 x 141)."""
    lat = common._FWI_NORTH - common.FWI_STEP * np.arange(105)
    lon = common._FWI_WEST + common.FWI_STEP * np.arange(141)
    return np.meshgrid(lat, lon, indexing="ij")


def fwi_day_reader() -> FwiDay:
    cube = common.Fwi()

    def day(date: pd.Timestamp) -> np.ndarray | None:
        days, values = cube.year(int(date.year))
        k = days.get_indexer([date])[0]
        return None if k < 0 else values[k]

    return day


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype="float64")) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * spec.EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def substitute_fwi(wide: pd.DataFrame, fires: pd.DataFrame, fwi_day: FwiDay,
                   grid: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Missing FWI at the nearest grid point: nearest valid point (haversine) at the same date, every day.

    Only missing values are filled, so a table that already applies the rule is left unchanged.
    A day absent from the files stays missing.
    """
    grid_lat, grid_lon = grid if grid is not None else fwi_grid()
    meta = fires.set_index("fire_id").loc[wide.index]
    out = wide.copy()
    requests = []
    for offset in (*spec.UP_TO_J, *spec.LEAD):
        name = spec.column(spec.FWI, offset)
        if name not in out.columns:
            continue
        gaps = np.flatnonzero(out[name].isna().to_numpy())
        requests.append(pd.DataFrame({"row": gaps, "column": name,
                                      "date": meta["date"].iloc[gaps].to_numpy() + np.timedelta64(offset, "D")}))
    report = {"asked": 0.0, "filled": 0.0, "max_distance_km": 0.0}
    if not requests:
        return out, report
    todo = pd.concat(requests, ignore_index=True)
    report["asked"] = float(len(todo))
    values = np.full(len(todo), np.nan)
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    for date, part in todo.groupby("date"):
        cube = fwi_day(pd.Timestamp(date))
        if cube is None:
            continue
        valid = np.isfinite(cube)
        if not valid.any():
            continue
        vlat, vlon, v = grid_lat[valid], grid_lon[valid], cube[valid]
        for index, row in zip(part.index, part["row"], strict=True):
            distance = haversine_km(lat[row], lon[row], vlat, vlon)
            nearest = int(np.argmin(distance))
            values[index] = v[nearest]
            report["max_distance_km"] = max(report["max_distance_km"], float(distance[nearest]))
    todo["value"] = values
    for name, part in todo.groupby("column"):
        filled = out[name].to_numpy(copy=True)
        filled[part["row"].to_numpy()] = part["value"].to_numpy()
        out[name] = filled
    report["filled"] = float(np.isfinite(values).sum())
    return out, report


def direct_fwi(fires: pd.DataFrame, offsets: Iterable[int] = (*spec.UP_TO_J, *spec.LEAD)) -> pd.DataFrame:
    """FWI at the nearest grid point, read from the files as e01 does: for the checks that precede weather."""
    cube = common.Fwi()
    i, j, inside = common.fwi_indices(fires["lon"], fires["lat"])
    parts = {}
    for offset in offsets:
        value, covered = cube.values(fires["date"] + pd.Timedelta(days=offset), i, j)
        parts[spec.column(spec.FWI, offset)] = np.where(inside & covered & np.isfinite(value), value, np.nan)
    return pd.DataFrame(parts, index=pd.Index(fires["fire_id"], name="fire_id"))


# ---------------------------------------------------------------- SPEI-3 (C3)
def closed_dekad_start(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First day of the last dekad whose end is strictly before each date."""
    dates = pd.DatetimeIndex(dates)
    month = dates.to_period("M").to_timestamp()
    previous = (month - pd.Timedelta(days=1)).to_period("M").to_timestamp() + pd.Timedelta(days=20)
    day = dates.day
    start = np.where(day <= 10, previous.to_numpy(),
                     np.where(day <= 20, month.to_numpy(), (month + pd.Timedelta(days=10)).to_numpy()))
    return pd.DatetimeIndex(start)


def spei3_files_reader(folder: Path | None = None) -> SpeiAt:
    """Reader of the EDO SPEI-3 files: value of the dekad starting on a date at the nearest 10 km cell."""
    folder = folder or common.lake.BRONZE / "edo"
    files = sorted(folder.glob("sem03_m_edo_*.nc"))
    if not files:
        raise FileNotFoundError(f"no EDO SPEI-3 files in {folder}: set WILDFIRE_BRONZE")

    def read(starts: pd.DatetimeIndex, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        import xarray as xr
        from pyproj import Transformer

        x, y = Transformer.from_crs("EPSG:4326", common.METRIC_CRS, always_xy=True).transform(lon, lat)
        out = np.full(len(starts), np.nan)
        for path in files:
            with xr.open_dataset(path) as ds:
                da = ds["sem03"]
                if "band" in da.dims:
                    da = da.isel(band=0, drop=True)
                t = pd.DatetimeIndex(da["time"].values).get_indexer(starts)
                sel = np.flatnonzero(t >= 0)
                if not len(sel):
                    continue
                cube = da.transpose("time", "lat", "lon").values
                cx, cy = da["lon"].values, da["lat"].values
                col = pd.Index(cx).get_indexer(x[sel], method="nearest")
                row = pd.Index(cy).get_indexer(y[sel], method="nearest")
                value = cube[t[sel], row, col].astype("float64")
                value[(np.abs(cx[col] - x[sel]) > 10_000) | (np.abs(cy[row] - y[sel]) > 10_000)] = np.nan
                out[sel] = value
        out[~np.isfinite(out) | (np.abs(out) > spec.SPEI_LIMIT)] = np.nan
        return out

    return read


def check_spei(delivered: pd.Series, fires: pd.DataFrame, spei_at: SpeiAt, tolerance: float = 1e-5) -> None:
    """C3: each delivered SPEI-3 is the one of the last dekad closed strictly before J."""
    meta = fires.set_index("fire_id").loc[delivered.index]
    starts = closed_dekad_start(pd.DatetimeIndex(meta["date"]))
    ends = np.where(starts.day < 21, (starts + pd.Timedelta(days=9)).to_numpy(),
                    (starts + pd.offsets.MonthEnd(0)).to_numpy())
    require(bool((ends < meta["date"].to_numpy()).all()), "C3: a SPEI-3 dekad does not end before J")
    expected = spei_at(starts, meta["lon"].to_numpy(), meta["lat"].to_numpy())
    got = delivered.to_numpy(dtype="float64")
    same = (np.isnan(got) & np.isnan(expected)) | (np.abs(got - expected) <= tolerance)
    require(bool(same.all()), f"C3: {int((~same).sum())} SPEI-3 values differ from the dekad closed before J")


# ---------------------------------------------------------------- static variables (C3)
def static_features(static: pd.DataFrame, fires: pd.DataFrame) -> pd.DataFrame:
    """The delivered static variables of section 3, indexed by fire_id; `lc_other` is dropped here."""
    require("fire_id" in static.columns, "C4: static table without fire_id")
    check_bijection(static["fire_id"], fires["fire_id"], "the static table")
    table = static.set_index("fire_id").reindex(fires["fire_id"].to_numpy()).rename_axis("fire_id")
    year = fires["year"].to_numpy()
    require({"lc_vintage", "pop_epoch"} <= set(table.columns), "C3: static table without vintage and epoch columns")
    require(bool((table["lc_vintage"].to_numpy() < year).all()), "C3: a land cover vintage is not before the fire year")
    require(bool((table["pop_epoch"].to_numpy() <= year).all()), "C3: a population epoch is after the fire year")
    return table[[c for c in spec.STATIC if c in table.columns]].astype("float64")


# ---------------------------------------------------------------- country (model variable)
def natural_earth_polygons():
    """One polygon per study country; the copy under WILDFIRE_BRONZE is preferred to a download."""
    path = common.lake.BRONZE / "reference" / "ne_countries.geojson"
    gdf = geo_ref.load_country_polygons(dissolve=True, path=path if path.exists() else None)
    gdf = gdf[gdf["country_key"].isin(spec.COUNTRY_CODES)].reset_index(drop=True)
    require(set(gdf["country_key"]) == set(spec.COUNTRY_CODES), "pays: a study country has no Natural Earth polygon")
    return gdf


def assign_countries(lon, lat, polygons) -> np.ndarray:
    """Study country containing each point, else the nearest study polygon (distance in EPSG:3035)."""
    import geopandas as gpd

    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    inside = gpd.sjoin(points, polygons[["country_key", "geometry"]], how="left", predicate="within")
    inside = inside.sort_values("country_key", kind="stable")
    code = inside[~inside.index.duplicated()]["country_key"].sort_index()
    outside = code[code.isna()].index
    if len(outside):
        near = gpd.sjoin_nearest(points.loc[outside].to_crs(common.METRIC_CRS),
                                 polygons[["country_key", "geometry"]].to_crs(common.METRIC_CRS), how="left")
        near = near.sort_values("country_key", kind="stable")
        code.loc[outside] = near[~near.index.duplicated()]["country_key"].sort_index()
    require(bool(code.notna().all()), "pays: a fire has no country")
    return code.to_numpy()


def country_codes(codes: np.ndarray) -> np.ndarray:
    """Rank of each country in the alphabetical list of the 38 codes: the categorical value of `pays`."""
    rank = pd.Index(spec.COUNTRY_CODES).get_indexer(codes)
    require(bool((rank >= 0).all()), "pays: a country outside the 38 codes")
    return rank.astype("int64")


# ---------------------------------------------------------------- absences and columns (section 4, C1)
def missing_shares(frame: pd.DataFrame, years: Iterable[int], columns: Iterable[str]) -> pd.Series:
    rows = frame[frame["year"].isin(list(years))]
    return pd.Series({c: float(rows[c].isna().mean()) if c in frame.columns else 1.0 for c in columns})


def declare_absences(frame: pd.DataFrame, years: Iterable[int] = spec.DEVELOPMENT_YEARS) -> tuple[dict[str, str], bool]:
    """Columns absent from the delivery or missing on more than 20 % of the fit years.

    A mandatory column in that case stops everything; a J+1 or J+2 column that
    would be mandatory only cancels the perfect forecast variant.
    """
    shares = missing_shares(frame, years, [c for c in spec.FEATURE_SETS["full_pp"]])
    absences = {}
    for name, share in shares.items():
        if name not in frame.columns:
            absences[name] = "absente de la livraison"
        elif share > spec.MISSING_LIMIT:
            absences[name] = f"manquante sur {share:.1%} des feux de 2018-2023"
    blocking = [c for c in spec.MANDATORY if c in absences]
    require(not blocking, f"mandatory columns absent, no training: {blocking}")
    return absences, not any(c in absences for c in spec.LEAD_REQUIRED)


def model_columns(name: str, absences: Iterable[str]) -> list[str]:
    """C1 and C2: the whitelist of the model, minus the declared absences."""
    whitelist = spec.FEATURE_SETS[name]
    require(len(whitelist) == len(set(whitelist)) == spec.COLUMN_COUNTS[name],
            f"C1: {name} lists {len(whitelist)} columns, expected {spec.COLUMN_COUNTS[name]}")
    require(not set(whitelist) & set(spec.EXCLUDED_STATIC), f"C1: {name} lists an excluded column")
    latest = max((o for c in whitelist if (o := spec.offset_of(c)) is not None), default=0)
    require(latest == spec.MAX_OFFSET[name], f"C2: {name} reaches J{latest:+d}, allowed J{spec.MAX_OFFSET[name]:+d}")
    gone = set(absences)
    return [c for c in whitelist if c not in gone]


def holdout_coverage(frame: pd.DataFrame, fit_years: Iterable[int], eval_years: Iterable[int],
                     columns: Iterable[str]) -> pd.DataFrame:
    """Missing share per column on the fit and evaluated years: counts only (section 4)."""
    columns = list(columns)
    out = pd.DataFrame({"fit_share": missing_shares(frame, fit_years, columns),
                        "eval_share": missing_shares(frame, eval_years, columns)})
    out["beyond_tolerance"] = out["eval_share"] - out["fit_share"] > spec.HOLDOUT_GAP_LIMIT
    return out.rename_axis("column").reset_index()


# ---------------------------------------------------------------- assembly
def assemble(population: pd.DataFrame, weather: pd.DataFrame, static: pd.DataFrame, polygons,
             fwi_day: FwiDay, spei_at: SpeiAt) -> Assembly:
    """Join every family on fire_id, apply the section 4 rules and run C2 to C4."""
    require(not population["fire_id"].duplicated().any(), "C4: duplicated fire_id in the population")
    daily = pivot_weather(weather, population)
    if spec.SPEI in daily.columns:
        check_spei(daily[spec.SPEI], population, spei_at)
    daily, substitution = substitute_fwi(daily, population, fwi_day)
    fixed = static_features(static, population)
    frame = population.copy()
    frame[spec.MONTH] = frame["date"].dt.month.astype("int64")
    frame[spec.COUNTRY] = country_codes(assign_countries(frame["lon"], frame["lat"], polygons))
    frame = frame.join(daily, on="fire_id").join(fixed, on="fire_id")
    require(len(frame) == len(population), "C4: the join changed the number of fires")
    absences, pp_available = declare_absences(frame)
    frame = frame.drop(columns=[c for c in absences if c in frame.columns])
    return Assembly(frame, absences, pp_available, substitution)


def load_assembly(population: pd.DataFrame | None = None) -> Assembly:
    """Assembly from the delivered files."""
    folder = tables_dir()
    for name in ("static.parquet", "weather_daily.parquet"):
        if not (folder / name).exists():
            raise CheckFailed(f"{folder / name} is missing")
    if population is None:
        population = load_population()
    return assemble(population, pd.read_parquet(folder / "weather_daily.parquet"),
                    pd.read_parquet(folder / "static.parquet"), natural_earth_polygons(),
                    fwi_day_reader(), spei3_files_reader())


def main() -> None:
    population = load_population()
    check_counts(population)
    result = load_assembly(population)
    for name in spec.FEATURE_SETS:
        print(f"{name}: {len(model_columns(name, result.absences))} columns")
    print(f"absent columns: {result.absences or 'none'}")
    print(f"perfect forecast variant available: {result.pp_available}")
    print(f"FWI substitution: {result.fwi_substitution}")
    target = common.CACHE / "features.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    result.frame.drop(columns=list(spec.TARGET_HA)).to_parquet(target, index=False)
    print(f"{target}: {len(result.frame)} rows (no target column)")


if __name__ == "__main__":
    main()
