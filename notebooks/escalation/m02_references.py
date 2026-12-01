"""References that are not gradient boosting: B0 (base rate), B1 (logistic on the FWI) and
B3 (climatology of the place), as defined in section 6 of the protocol."""

from __future__ import annotations

import warnings
from collections.abc import Iterable

import m00_spec as spec
import numpy as np
import pandas as pd
from m00_spec import require
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import BallTree


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype="float64"), 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


# ---------------------------------------------------------------- B0, B1
def base_rate(y: np.ndarray) -> float:
    y = np.asarray(y, dtype="float64")
    require(len(y) > 0 and bool(np.isfinite(y).all()), "B0: unreadable or empty fit target")
    return float(y.mean())


def b1_predict(fit_fwi: np.ndarray, fit_y: np.ndarray, fwi: np.ndarray) -> np.ndarray:
    """Unpenalised logistic regression on log(1 + FWI); missing FWI takes the median of the fit years."""
    fit_fwi = np.asarray(fit_fwi, dtype="float64")
    fill = np.nanmedian(fit_fwi)

    def design(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype="float64")
        return np.log1p(np.where(np.isnan(values), fill, values))[:, None]

    with warnings.catch_warnings():
        # `penalty=None` is the wording of the protocol; scikit-learn 1.8 deprecates the spelling only
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
        warnings.filterwarnings("ignore", message=".*penalty.*", category=UserWarning)
        model = LogisticRegression(penalty=None).fit(design(fit_fwi), np.asarray(fit_y).astype(int))
    return model.predict_proba(design(fwi))[:, 1]


def danger_class_rates(fit_fwi: np.ndarray, fit_y: np.ndarray) -> pd.DataFrame:
    """Fit rate per EFFIS danger class; a value equal to a bound belongs to the upper class."""
    fit_fwi = np.asarray(fit_fwi, dtype="float64")
    known = np.isfinite(fit_fwi)
    group = np.digitize(fit_fwi[known], spec.DANGER_BOUNDS)
    table = pd.DataFrame({"danger_class": group, "y": np.asarray(fit_y, dtype="float64")[known]})
    out = table.groupby("danger_class")["y"].agg(["size", "sum", "mean"]).reindex(range(len(spec.DANGER_BOUNDS) + 1))
    out.columns = ["fires", "positives", "rate"]
    out.insert(0, "lower_bound", [0.0, *spec.DANGER_BOUNDS])
    return out.reset_index()


# ---------------------------------------------------------------- B3
class Neighbours:
    """Fires of each year within each radius of every fire: haversine distance, centroids."""

    def __init__(self, frame: pd.DataFrame, radii_km: Iterable[float]):
        self.year = frame["year"].to_numpy()
        self.country = frame[spec.COUNTRY].to_numpy()
        self.size = len(frame)
        self.years = tuple(int(a) for a in np.unique(self.year))
        points = np.radians(frame[["lat", "lon"]].to_numpy(dtype="float64"))
        radii_km = tuple(float(r) for r in radii_km)
        self.pairs: dict[tuple[float, int], tuple[np.ndarray, np.ndarray]] = {}
        for a in self.years:
            rows = np.flatnonzero(self.year == a)
            tree = BallTree(points[rows], metric="haversine")
            for radius in radii_km:
                found = tree.query_radius(points, r=radius / spec.EARTH_RADIUS_KM)
                lengths = np.fromiter((len(f) for f in found), dtype="int64", count=self.size)
                scored = np.repeat(np.arange(self.size, dtype="int32"), lengths)
                neighbour = rows[np.concatenate(found).astype("int64")].astype("int32")
                self.pairs[float(radius), a] = scored, neighbour

    def counts(self, radius: float, year: int, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fires and large fires of `year` within `radius` of every fire."""
        scored, neighbour = self.pairs[float(radius), year]
        n = np.bincount(scored, minlength=self.size).astype("float64")
        k = np.bincount(scored, weights=y[neighbour], minlength=self.size)
        return n, k


def b3_scores(hood: Neighbours, y: np.ndarray, pool_years: Iterable[int], radius: float, weight: float) -> np.ndarray:
    """(k + m p_c) / (n + m) for every fire, with E = the fires of `pool_years` minus the year of the fire.

    Callers pass the training years of a fold, or the fit years of the split: never an evaluated
    year (C5). Only the labels of the pool years are read.
    """
    pool_years = tuple(sorted(int(a) for a in pool_years))
    y = np.asarray(y, dtype="float64")
    in_pool = np.isin(hood.year, pool_years)
    require(bool(np.isfinite(y[in_pool]).all()), "C5: unreadable label in the B3 pool")
    labels = np.where(in_pool, y, 0.0)
    per_year = {a: hood.counts(radius, a, labels) for a in pool_years if a in hood.years}
    out = np.full(hood.size, np.nan)
    countries = len(spec.COUNTRY_CODES)
    for scored_year in hood.years:
        rows = np.flatnonzero(hood.year == scored_year)
        used = [a for a in per_year if a != scored_year]
        require(scored_year not in used, "C5: the year of the scored fire is in the B3 pool")
        pool = np.isin(hood.year, used)
        require(bool(pool.any()), f"B3: empty pool for the fires of {scored_year}")
        share = labels[pool].mean()
        n_country = np.bincount(hood.country[pool], minlength=countries).astype("float64")
        k_country = np.bincount(hood.country[pool], weights=labels[pool], minlength=countries)
        p_country = (k_country + spec.B3_PRIOR * share) / (n_country + spec.B3_PRIOR)
        n = sum(per_year[a][0][rows] for a in used)
        k = sum(per_year[a][1][rows] for a in used)
        out[rows] = (k + weight * p_country[hood.country[rows]]) / (n + weight)
    return out


def choose_b3(hood: Neighbours, y: np.ndarray, split: spec.Split,
              settings: spec.Settings) -> tuple[float, float, pd.DataFrame]:
    """Radius and weight with the lowest log loss over the test rows of the rolling folds, pooled.

    An exact tie keeps the first pair of the grid (smallest radius, then smallest weight).
    """
    require(not set(split.fit_years) & set(split.eval_years), "C5: evaluated year among the fit years")
    rows = []
    for radius in settings.b3_radii_km:
        for weight in settings.b3_weights:
            p, truth = [], []
            for train_years, test_year in split.folds:
                require(not set((*train_years, test_year)) & set(split.eval_years), "C5: evaluated year in a fold")
                test = hood.year == test_year
                p.append(b3_scores(hood, y, train_years, radius, weight)[test])
                truth.append(y[test])
            rows.append({"radius_km": radius, "weight": weight,
                         "log_loss": log_loss(np.concatenate(p), np.concatenate(truth))})
    table = pd.DataFrame(rows)
    best = table.loc[table["log_loss"].idxmin()]
    return float(best["radius_km"]), float(best["weight"]), table
