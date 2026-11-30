"""Q7 and Q8: counts behind the proposed split (the holdout is only counted), and
the size of two traps: clustered fires and the season mix.

    uv run python notebooks/escalation/f09_split_risks.py
"""

from __future__ import annotations

import common
import numpy as np
import pandas as pd

PERIODS = {
    "early_2016_2017": common.EARLY_YEARS,
    "train_2018_2021": common.TRAIN_YEARS,
    "valid_2022_2023": common.VALID_YEARS,
    "holdout_2024_2025": common.HOLDOUT_YEARS,
}
RADII_KM = (10, 25)


def targets(pop: pd.DataFrame) -> dict[str, float]:
    q90 = pop.loc[pop["year"].isin(common.TRAIN_YEARS), "area_ha"].quantile(0.90)
    return {"ge500": 500.0, "ge1000": 1000.0, "q90_train": float(q90)}


def block_counts(pop: pd.DataFrame, thr: dict[str, float], scopes: dict[str, tuple[int, ...]]) -> pd.DataFrame:
    """Positives, and the (ISO week, country) blocks they sit in: the units a block bootstrap resamples."""
    iso = pop["date"].dt.isocalendar()
    block = iso["year"].astype(str) + "-" + iso["week"].astype(str) + "-" + pop["country_key"]
    rows = []
    for scope, years in scopes.items():
        sel = pop["year"].isin(years)
        for name, value in thr.items():
            positive = sel & (pop["area_ha"] >= value)
            n_pos = int(positive.sum())
            per_country = pop.loc[positive, "country_key"].value_counts()
            rows.append({
                "scope": scope, "target": name, "fires": int(sel.sum()), "positives": n_pos,
                "base_rate": n_pos / int(sel.sum()),
                "blocks_week_country": int(block[sel].nunique()),
                "blocks_with_a_positive": int(block[positive].nunique()),
                "countries_with_10_positives": int((per_country >= 10).sum()),
                # half width of a 95 % interval on a recall of 0.5, positives taken as independent
                "recall_half_width_if_independent": float(1.96 * np.sqrt(0.25 / n_pos)),
                "recall_half_width_if_blocks": float(1.96 * np.sqrt(0.25 / block[positive].nunique())),
            })
    return pd.DataFrame(rows)


def partial_2026(df: pd.DataFrame) -> pd.DataFrame:
    pop = common.population(df, years=(2026,))
    fwi = common.Fwi()
    _, covered = fwi.values(pop["date"], *common.fwi_indices(pop["lon"], pop["lat"])[:2])
    return pd.DataFrame([
        ("population fires in 2026", len(pop)),
        ("with a FWI value file on the start day", int(covered.sum())),
        ("still in a provisional class (not FireSeason)", int((pop["CLASS"] != "FireSeason").sum())),
        ("last fire date", pop["date"].max().date().isoformat()),
    ], columns=["item", "value"])


def clustering(pop: pd.DataFrame) -> pd.DataFrame:
    """Share of all population fires with another population fire close by, just before or the same day."""
    sel = pop[pop["year"].isin(common.OPEN_YEARS)].reset_index(drop=True)
    xy = np.radians(sel[["lat", "lon"]].to_numpy())
    day = ((sel["date"] - sel["date"].min()).dt.days).to_numpy()
    order = np.argsort(day, kind="stable")
    xy, day = xy[order], day[order]
    flags = {(r, w): np.zeros(len(sel), dtype=bool) for r in RADII_KM for w in ("previous_1_7_days", "same_day")}
    for k in range(len(sel)):
        lo, hi = np.searchsorted(day, [day[k] - 7, day[k] + 1])
        others = np.arange(lo, hi)
        others = others[others != k]
        if not len(others):
            continue
        dlat = xy[others, 0] - xy[k, 0]
        dlon = (xy[others, 1] - xy[k, 1]) * np.cos(xy[k, 0])
        dist = 6371.0 * np.hypot(dlat, dlon)
        before = day[others] < day[k]
        for r in RADII_KM:
            flags[(r, "previous_1_7_days")][k] = bool((before & (dist <= r)).any())
            flags[(r, "same_day")][k] = bool((~before & (dist <= r)).any())
    return pd.DataFrame([{"radius_km": r, "window": w, "fires": len(sel), "with_a_neighbour": int(f.sum()),
                          "share": float(f.mean())} for (r, w), f in flags.items()])


def months(pop: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(pop["group"], pop["date"].dt.month)
    t.columns = [f"m{m:02d}" for m in t.columns]
    t.loc["total"] = t.sum()
    n = t.sum(axis=1)
    t["share_jan_apr"] = t[["m01", "m02", "m03", "m04"]].sum(axis=1) / n
    t["share_jun_sep"] = t[["m06", "m07", "m08", "m09"]].sum(axis=1) / n
    return t.reset_index()


def main() -> None:
    df = common.load_perimeters()
    pop = common.population(df, years=common.ALL_YEARS)
    thr = targets(pop)
    common.write(block_counts(pop, thr, PERIODS), "f09_split_counts.csv")
    folds = {}
    for test in (2021, 2022, 2023):
        folds[f"fold_{test}_train"] = tuple(range(common.TRAIN_YEARS[0], test))
        folds[f"fold_{test}_test"] = (test,)
    common.write(block_counts(pop, thr, folds), "f09_rolling_folds.csv")
    common.write(partial_2026(df), "f09_partial_2026.csv")
    common.write(clustering(pop), "f09_clustering.csv")
    common.write(months(pop[pop["year"].isin(common.STUDY_YEARS)]), "f09_fires_by_group_month.csv")


if __name__ == "__main__":
    main()
