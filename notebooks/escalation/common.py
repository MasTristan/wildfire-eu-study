"""Shared constants and loaders for the escalation feasibility study.

Counts, base rates, coverage and costs only: no model, and no table that crosses
a candidate predictor with the final burnt area.

Inputs are read only, through the WILDFIRE_* variables of src/lake.py (plus
WILDFIRE_SPIKE_RAW for the Q1 spike downloads). Small CSV outputs go to out/;
the perimeter cache goes to data/interim/escalation (gitignored).
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import lake  # noqa: E402

# the largest EFFIS pages exceed GDAL's default per-object guard
os.environ.setdefault("OGR_GEOJSON_MAX_OBJ_SIZE", "0")

OUT = Path(__file__).resolve().parent / "out"
CACHE = Path(os.getenv("WILDFIRE_ESCALATION_CACHE") or ROOT / "data" / "interim" / "escalation")
PERIMETER_DIR = lake.BRONZE / "effis_perimeters"
FWI_DIR = lake.BRONZE / "cds_fwi"
EVENTS = lake.GOLD_STAR / "fact_fireevent.parquet"
SPIKE_RAW = Path(os.getenv("WILDFIRE_SPIKE_RAW") or lake.BRONZE / "spike_q1")
COUNTRY_REF = ROOT / "src" / "transform" / "reference" / "country_reference.csv"

# candidate design, discussed in FEASIBILITY.md
MIN_AREA_HA = 30
THRESHOLDS_HA = (100, 500, 1000)
QUANTILES = (0.90, 0.95)
EARLY_YEARS = (2016, 2017)  # incomplete mapping between 30 and 100 ha, see f01
TRAIN_YEARS = tuple(range(2018, 2022))
VALID_YEARS = (2022, 2023)
HOLDOUT_YEARS = (2024, 2025)
STUDY_YEARS = TRAIN_YEARS + VALID_YEARS + HOLDOUT_YEARS
ALL_YEARS = EARLY_YEARS + STUDY_YEARS  # full calendar years of the layer
# years on which distributions (not only counts) may be computed
OPEN_YEARS = EARLY_YEARS + TRAIN_YEARS + VALID_YEARS

GROUPS = {
    "iberie": ["ES", "PT"],
    "france_italie": ["FR", "IT", "MT"],
    "balkans_grece": ["GR", "AL", "BA", "BG", "HR", "MD", "ME", "MK", "RO", "RS", "SI", "XK"],
    "turquie_chypre": ["TR", "CY", "GE"],
    "nord_centre": ["AT", "BE", "CH", "CZ", "DE", "DK", "EE", "FI", "GB", "HU", "IE", "LT", "LV",
                    "NL", "NO", "PL", "SE", "SK"],
    "ukraine_russie": ["UA", "RU"],
    "afrique_nord_levant": ["DZ", "EG", "IL", "JO", "LB", "LY", "MA", "PS", "SY", "TN"],
}
EUROPE_GROUPS = ("iberie", "france_italie", "balkans_grece", "turquie_chypre", "nord_centre")
GROUP_OF = {c: g for g, countries in GROUPS.items() for c in countries}

METRIC_CRS = "EPSG:3035"
FWI_STEP = 0.5
_FWI_NORTH, _FWI_WEST = 72.0, -25.0


def write(df: pd.DataFrame, name: str, index: bool = False) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=index, lineterminator="\n", float_format="%.6g")
    print(f"\n== out/{name}")
    with pd.option_context("display.width", 200, "display.max_columns", 40, "display.max_rows", 80):
        print(df.to_string(index=index, max_rows=80))
    return df


def load_perimeters():
    """All EFFIS perimeters (one row per id) with parsed dates and geometry."""
    import geopandas as gpd

    cache = CACHE / "perimeters.parquet"
    pages = sorted(PERIMETER_DIR.glob("page_*.geojson"))
    if not pages:
        raise FileNotFoundError(f"no EFFIS pages in {PERIMETER_DIR}: set WILDFIRE_BRONZE")
    if cache.exists() and cache.stat().st_mtime > max(p.stat().st_mtime for p in pages):
        return gpd.read_parquet(cache)
    raw = pd.concat([gpd.read_file(p) for p in pages], ignore_index=True)
    raw["id"] = raw["id"].astype(str)
    df = raw.drop_duplicates("id").reset_index(drop=True)
    ref = pd.read_csv(COUNTRY_REF)
    df["country_key"] = df["COUNTRY"].map(dict(zip(ref["effis_raw_code"], ref["country_key"], strict=True)))
    df["group"] = df["country_key"].map(GROUP_OF)
    for src, dst in (("FIREDATE", "fire_ts"), ("FINALDATE", "final_ts"), ("LASTUPDATE", "update_ts")):
        df[dst] = pd.to_datetime(df[src].astype(str), format="ISO8601")
    df["date"] = df["fire_ts"].dt.normalize()
    df["year"] = df["date"].dt.year
    df["area_ha"] = pd.to_numeric(df["AREA_HA"])
    df = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
    # planar centroid in degrees, as src/transform/fact_fireevent.py computes it
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS")
        c = df.geometry.centroid
    df["lon"], df["lat"] = c.x, c.y
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def population(df: pd.DataFrame, years=STUDY_YEARS, groups=EUROPE_GROUPS, min_area: float = MIN_AREA_HA):
    """Candidate population: fires mapped at `min_area` ha or more in the European groups."""
    keep = df["year"].isin(years) & df["group"].isin(groups) & (df["area_ha"] >= min_area)
    return df[keep].reset_index(drop=True)


def fwi_indices(lon, lat) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row, column and in-domain flag of the nearest 0.5 degree FWI grid point."""
    i = np.round((_FWI_NORTH - np.asarray(lat, dtype="float64")) / FWI_STEP).astype("int64")
    j = np.round((np.asarray(lon, dtype="float64") - _FWI_WEST) / FWI_STEP).astype("int64")
    inside = (i >= 0) & (i < 105) & (j >= 0) & (j < 141)
    return np.clip(i, 0, 104), np.clip(j, 0, 140), inside


class Fwi:
    """The v1 daily FWI cube (0.5 degree), one year loaded at a time."""

    def __init__(self):
        self._cache: dict[int, tuple[pd.DatetimeIndex, np.ndarray]] = {}

    def year(self, year: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
        import xarray as xr

        if year not in self._cache:
            path = FWI_DIR / f"fwi_{year}.nc"
            with xr.open_dataset(path) as ds:
                assert float(ds.latitude[0]) == _FWI_NORTH and float(ds.longitude[0]) == _FWI_WEST
                self._cache[year] = (pd.DatetimeIndex(ds["valid_time"].values).normalize(),
                                     ds["fwinx"].values)
        return self._cache[year]

    def values(self, dates: pd.Series, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """FWI at (date, row, column); second array: False when the date is not in the files."""
        dates = pd.DatetimeIndex(dates)
        out = np.full(len(dates), np.nan)
        covered = np.zeros(len(dates), dtype=bool)
        for year in np.unique(dates.year):
            sel = np.flatnonzero(dates.year == year)
            days, cube = self.year(int(year))
            t = days.get_indexer(dates[sel])
            ok = t >= 0
            covered[sel[ok]] = True
            out[sel[ok]] = cube[t[ok], i[sel[ok]], j[sel[ok]]]
        return out, covered
