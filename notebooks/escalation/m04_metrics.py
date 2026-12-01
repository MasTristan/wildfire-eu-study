"""Metrics, block bootstrap, calibration readings and the verdict of criterion A (sections 7 and 8)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import m00_spec as spec
import numpy as np
import pandas as pd
from m00_spec import require
from sklearn.metrics import average_precision_score


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype="float64") - y) ** 2))


def skill(model: float, reference: float) -> float:
    return 1.0 - model / reference


def pr_auc(p: np.ndarray, y: np.ndarray) -> float:
    return float(average_precision_score(y.astype(int), p)) if y.sum() > 0 else float("nan")


def gain(p: Mapping[str, np.ndarray], y: np.ndarray, model: str, references: Sequence[str]) -> float:
    """G = 1 - BS_model / min(BS of the references), the best one chosen on the evaluated set."""
    return skill(brier(p[model], y), min(brier(p[r], y) for r in references))


# ---------------------------------------------------------------- block bootstrap
def block_keys(dates: pd.Series, countries: pd.Series, scheme: str = "week_country") -> np.ndarray:
    """ISO week (of a given ISO year) x EFFIS country, or the ISO week alone (S5)."""
    iso = pd.DatetimeIndex(dates).isocalendar()
    week = (iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)).to_numpy(dtype=str)
    if scheme == "week":
        return week
    require(scheme == "week_country", f"unknown block scheme {scheme}")
    return np.char.add(np.char.add(week, "-"), np.asarray(countries, dtype=str))


class BlockBootstrap:
    """Resampling of whole blocks with replacement; the same draws serve every quantity."""

    def __init__(self, keys: np.ndarray, replicates: int, seed: int = 42):
        names, self.block = np.unique(keys, return_inverse=True)
        self.blocks = len(names)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, self.blocks, size=(replicates, self.blocks))
        offsets = np.arange(replicates)[:, None] * self.blocks
        counts = np.bincount((draws + offsets).ravel(), minlength=replicates * self.blocks)
        self.counts = counts.reshape(replicates, self.blocks).astype("float64")
        self.sizes = np.bincount(self.block, minlength=self.blocks).astype("float64")

    def means(self, values: np.ndarray) -> np.ndarray:
        """Mean over the resampled rows of each column of `values` (rows x columns), per replicate."""
        values = np.asarray(values, dtype="float64")
        if values.ndim == 1:
            values = values[:, None]
        sums = np.zeros((self.blocks, values.shape[1]))
        np.add.at(sums, self.block, values)
        return (self.counts @ sums) / (self.counts @ self.sizes)[:, None]


def interval(samples: np.ndarray) -> tuple[float, float]:
    low, high = np.nanpercentile(samples, [2.5, 97.5])
    return float(low), float(high)


def squared_errors(p: Mapping[str, np.ndarray], y: np.ndarray, names: Sequence[str]) -> np.ndarray:
    return np.column_stack([(p[n] - y) ** 2 for n in names])


def gain_replicates(boot: BlockBootstrap, p: Mapping[str, np.ndarray], y: np.ndarray, model: str,
                    references: Sequence[str]) -> np.ndarray:
    """G of each replicate; the minimum over the references is taken again in every replicate."""
    bs = boot.means(squared_errors(p, y, [model, *references]))
    return 1.0 - bs[:, 0] / bs[:, 1:].min(axis=1)


# ---------------------------------------------------------------- calibration readings
def reliability(p: np.ndarray, y: np.ndarray, bins: int = spec.RELIABILITY_BINS) -> pd.DataFrame:
    """Classes of equal size by predicted probability (ties keep the row order)."""
    order = np.argsort(p, kind="stable")
    rows = [{"bin": k + 1, "fires": len(part), "mean_predicted": float(p[part].mean()),
             "observed": float(y[part].mean())}
            for k, part in enumerate(np.array_split(order, bins)) if len(part)]
    return pd.DataFrame(rows)


def brier_decomposition(p: np.ndarray, y: np.ndarray, bins: int = spec.RELIABILITY_BINS) -> dict[str, float]:
    """Brier = reliability - resolution + uncertainty + residual of the grouping into classes."""
    table = reliability(p, y, bins)
    weight = table["fires"] / table["fires"].sum()
    base = float(np.mean(y))
    rel = float((weight * (table["mean_predicted"] - table["observed"]) ** 2).sum())
    res = float((weight * (table["observed"] - base) ** 2).sum())
    unc = base * (1 - base)
    total = brier(p, y)
    return {"brier": total, "reliability": rel, "resolution": res, "uncertainty": unc,
            "binning_residual": total - (rel - res + unc)}


def recalibrate_intercept(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logistic regression on the predicted logit with the slope fixed at 1: only the intercept moves.

    Reading only (section 7): the one fit allowed on the evaluated years.
    """
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    logit = np.log(clipped / (1 - clipped))
    target = float(np.sum(y))
    require(0 < target < len(y), "recalibration needs both classes")
    low, high = -50.0, 50.0
    for _ in range(100):  # the expected count increases with the intercept
        middle = (low + high) / 2
        if np.sum(1 / (1 + np.exp(-(logit + middle)))) > target:
            high = middle
        else:
            low = middle
    return 1 / (1 + np.exp(-(logit + (low + high) / 2)))


def top_share(p: np.ndarray, y: np.ndarray, share: float = 0.10) -> dict[str, float]:
    """Large fires caught in the highest predicted decile, and the precision of that decile (E6)."""
    k = int(round(share * len(p)))
    top = np.argsort(-p, kind="stable")[:k]
    return {"fires_in_top": k, "recall": float(y[top].sum() / y.sum()) if y.sum() else float("nan"),
            "precision": float(y[top].mean()) if k else float("nan")}


# ---------------------------------------------------------------- criterion (section 8)
@dataclass(frozen=True)
class CriterionInput:
    """Unrounded values on the evaluated set, pooled and per year."""

    gain: float
    low_week_country: float
    low_week: float
    high_week_country: float
    high_week: float
    gain_by_year: Mapping[int, float]
    low_by_year: Mapping[int, float]  # main bootstrap, formulation B only
    brier_model: float
    brier_b0: float
    brier_model_by_year: Mapping[int, float]
    brier_b0_by_year: Mapping[int, float]


def conditions_a(c: CriterionInput) -> dict[int, bool]:
    return {
        1: bool(c.gain >= spec.GAIN_MIN),
        2: bool(min(c.low_week_country, c.low_week) > 0),
        3: bool(len(c.gain_by_year) > 0 and all(g >= spec.GAIN_YEAR_MIN for g in c.gain_by_year.values())),
        4: bool(c.brier_model < c.brier_b0),
    }


def formulation_b(c: CriterionInput) -> bool:
    return all(c.gain_by_year[a] >= spec.GAIN_B_MIN and c.low_by_year[a] > 0
               and c.brier_model_by_year[a] < c.brier_b0_by_year[a] for a in c.gain_by_year)


@dataclass(frozen=True)
class Verdict:
    met: bool
    headline: str
    conditions: dict[int, bool]
    modality: str | None
    mentions: tuple[str, ...]


def verdict_a(c: CriterionInput, gain_ns: float | None, gain_j1: float | None) -> Verdict:
    """Criterion A with its mandatory mentions (NS, J-1) or the first modality that applies."""
    met_by = conditions_a(c)
    if all(met_by.values()):
        require(gain_ns is not None and gain_j1 is not None, "verdict: G of the NS and J-1 variants is required")
        assert gain_ns is not None and gain_j1 is not None
        mentions = tuple(spec.MENTIONS[key] for key, value in (("ns", gain_ns), ("j1", gain_j1))
                         if not value >= spec.MENTION_MIN)
        headline = ", ".join(["critère atteint", *mentions])
        return Verdict(True, headline, met_by, None, mentions)
    modality = None
    if met_by[1] and not met_by[3]:
        modality = "gain non reproduit sur les deux années"
    elif not met_by[2]:
        modality = "pas de gain démontré"
    elif not met_by[1]:
        modality = "gain positif sous la barre"
    missed = [str(k) for k, ok in met_by.items() if not ok]
    word = "condition manquée" if len(missed) == 1 else "conditions manquées"
    headline = f"critère non atteint ({word} : {', '.join(missed)})"
    if modality:
        headline += f" : {modality}"
    return Verdict(False, headline, met_by, modality, ())


def calibration_sentence(gain_raw: float, gain_recalibrated: float) -> str | None:
    """The protocol sets the condition and leaves the wording open."""
    if gain_raw >= spec.GAIN_MIN and gain_recalibrated < spec.CALIBRATION_GAIN_MIN:
        return (f"Calibration : G brut {gain_raw:.4f} (au moins {spec.GAIN_MIN}), G après recalage d'intercept "
                f"{gain_recalibrated:.4f} (sous {spec.CALIBRATION_GAIN_MIN}).")
    return None
