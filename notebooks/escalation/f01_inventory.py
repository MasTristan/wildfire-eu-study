"""Q1, selection: EFFIS mapping floor by year and country, effect of CLASS, population funnel.

Size floors and quantiles are computed on 2016-2023 only (plus the partial 2026,
outside the study); the 2024-2025 holdout appears as counts only.

    uv run python notebooks/escalation/f01_inventory.py
"""

from __future__ import annotations

import json

import common
import numpy as np
import pandas as pd

BINS = [0, 1, 10, 30, 50, 100, 500, 1000, np.inf]
LABELS = ["lt1", "1_10", "10_30", "30_50", "50_100", "100_500", "500_1000", "ge1000"]
QS = {"min": 0.0, "p01": 0.001, "p1": 0.01, "p5": 0.05, "p10": 0.10, "p25": 0.25}


def reconcile(df: pd.DataFrame) -> pd.DataFrame:
    n_raw = sum(len(json.loads(p.read_text(encoding="utf-8"))["features"])
                for p in sorted(common.PERIMETER_DIR.glob("page_*.geojson")))
    fact = pd.read_parquet(common.EVENTS)
    effis = fact[fact["source_key"] == "EFFIS_RDA"]
    both = df.assign(key="EFFIS_" + df["id"]).merge(
        effis[["fire_event_key", "firedate_key", "area_ha", "centroid_lat"]],
        left_on="key", right_on="fire_event_key", suffixes=("", "_fact"))
    rows = [
        ("raw features in the GeoJSON pages", n_raw),
        ("unique ids", len(df)),
        ("ids with a mapped country", int(df["country_key"].notna().sum())),
        ("EFFIS rows in fact_fireevent", len(effis)),
        ("BDIFF rows in fact_fireevent", int((fact["source_key"] == "BDIFF").sum())),
        ("EFFIS rows of 500 ha or more in fact_fireevent", int((effis["area_ha"] >= 500).sum())),
        ("ids joined to fact_fireevent", len(both)),
        ("joined rows with a different date", int((both["date"] != both["firedate_key"]).sum())),
        ("joined rows with a different area", int((both["area_ha"] != both["area_ha_fact"]).sum())),
        ("joined rows with a centroid latitude off by more than 1e-6", int(((both["lat"] - both["centroid_lat"]).abs() > 1e-6).sum())),
        ("rows with a non-integer AREA_HA", int((df["area_ha"] % 1 != 0).sum())),
        ("rows with AREA_HA = 0", int((df["area_ha"] == 0).sum())),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])


def size_bins(df: pd.DataFrame) -> pd.DataFrame:
    cls = pd.cut(df["area_ha"], BINS, labels=LABELS, right=False)
    t = pd.crosstab(df["year"], cls).reindex(columns=LABELS, fill_value=0)
    t.insert(0, "n", t.sum(axis=1))
    return t.reset_index()


def floor(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = df.groupby(keys)["area_ha"]
    out = pd.DataFrame({name: g.quantile(q) for name, q in QS.items()})
    out.insert(0, "n", g.size())
    return out.reset_index()


def by_country_year(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["group", "country_key", "year"]
    g = df.groupby(keys)["area_ha"]
    out = pd.DataFrame({
        "n": g.size(),
        "n_lt30": g.apply(lambda a: int((a < common.MIN_AREA_HA).sum())),
        "n_ge30": g.apply(lambda a: int((a >= common.MIN_AREA_HA).sum())),
    }).reset_index()
    open_rows = df[df["year"] < min(common.HOLDOUT_YEARS)]
    q = floor(open_rows, keys).drop(columns=["n", "p01", "p1", "p25"])
    return out.merge(q, on=keys, how="left")


def funnel(df: pd.DataFrame) -> pd.DataFrame:
    eu = df["group"].isin(common.EUROPE_GROUPS)
    big = df["area_ha"] >= common.MIN_AREA_HA
    out = pd.DataFrame({
        "all": df.groupby("year").size(),
        "all_ge30": df[big].groupby("year").size(),
        "ukraine_russia_ge30": df[big & (df["group"] == "ukraine_russie")].groupby("year").size(),
        "north_africa_levant_ge30": df[big & (df["group"] == "afrique_nord_levant")].groupby("year").size(),
        "candidate_population": df[big & eu].groupby("year").size(),
    })
    return out.fillna(0).astype(int).reset_index()


def population_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per size class of the candidate population, and two completeness ratios."""
    t = size_bins(common.population(df, years=common.ALL_YEARS))
    t = t.drop(columns=["lt1", "1_10", "10_30"])
    t["ratio_30_50_over_100_500"] = t["30_50"] / t["100_500"]
    t["ratio_50_100_over_100_500"] = t["50_100"] / t["100_500"]
    return t


def main() -> None:
    df = common.load_perimeters()
    common.write(reconcile(df), "f01_reconcile.csv")
    common.write(size_bins(df), "f01_size_bins_by_year.csv")
    common.write(floor(df[~df["year"].isin(common.HOLDOUT_YEARS)], ["year"]), "f01_floor_by_year.csv")
    common.write(by_country_year(df), "f01_floor_by_country_year.csv")
    classes = pd.crosstab(df["year"], df["CLASS"]).reset_index()
    common.write(classes, "f01_class_counts.csv")
    common.write(population_bins(df), "f01_population_size_bins.csv")
    common.write(floor(df[df["year"] == 2026], ["CLASS"]), "f01_floor_by_class_2026.csv")
    common.write(funnel(df), "f01_population_funnel.csv")
    last = df.groupby("year")["date"].agg(["min", "max"]).reset_index()
    common.write(last, "f01_date_range.csv")


if __name__ == "__main__":
    main()
