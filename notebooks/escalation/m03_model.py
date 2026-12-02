"""LightGBM models of the protocol (section 5): grid, rolling folds, refit on the fit
years and average of the seeded models. The full model, B2, B4, B5 and every variant go
through the same procedure."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import lightgbm as lgb
import m00_spec as spec
import numpy as np
import pandas as pd
from m00_spec import require

Combo = dict[str, float]


@dataclass
class Design:
    """Input columns of one model; B4 adds the B3 score, which depends on the fit years."""

    name: str
    columns: list[str]
    climatology: Callable[[tuple[int, ...]], np.ndarray] | None = None

    def matrix(self, frame: pd.DataFrame, rows: np.ndarray, fit_years: Iterable[int]) -> pd.DataFrame:
        stored = [c for c in self.columns if c != spec.B3_SCORE]
        out = frame.iloc[rows][stored].reset_index(drop=True)
        if spec.B3_SCORE in self.columns:
            require(self.climatology is not None, f"{self.name}: no climatology for the B3 score")
            assert self.climatology is not None
            out[spec.B3_SCORE] = self.climatology(tuple(fit_years))[rows]
        out = out[self.columns]
        require(not set(out.columns) & set(spec.TARGET_HA), f"C1: target among the columns of {self.name}")
        return out


@dataclass(frozen=True)
class Choice:
    num_leaves: int
    min_data_in_leaf: int
    lambda_l2: float
    feature_fraction: float
    iterations: int
    log_loss: float
    bound_reached: bool

    @property
    def combo(self) -> Combo:
        return {"num_leaves": self.num_leaves, "min_data_in_leaf": self.min_data_in_leaf,
                "lambda_l2": self.lambda_l2, "feature_fraction": self.feature_fraction}


def grid(settings: spec.Settings) -> list[Combo]:
    names = ("num_leaves", "min_data_in_leaf", "lambda_l2", "feature_fraction")
    values = (settings.num_leaves, settings.min_data_in_leaf, settings.lambda_l2, settings.feature_fraction)
    return [dict(zip(names, c, strict=True)) for c in itertools.product(*values)]


def parameters(combo: Combo, settings: spec.Settings, seed: int) -> dict:
    return {**spec.FIXED_PARAMS, **combo, "num_threads": settings.num_threads, "seed": seed, "verbosity": -1}


def training_rows(frame: pd.DataFrame, y: np.ndarray, years: Iterable[int], split: spec.Split) -> np.ndarray:
    """C5: rows of a fit, never from an evaluated year, with a readable label."""
    years = tuple(years)
    require(not set(years) & set(split.eval_years), f"C5: evaluated year in a fit ({years})")
    require(set(years) <= set(split.fit_years), f"C5: {years} outside the fit years of {split.name}")
    rows = np.flatnonzero(frame["year"].isin(years).to_numpy())
    require(len(rows) > 0 and bool(np.isfinite(y[rows]).all()), "C5: empty fit or unreadable label")
    return rows


def _dataset(x: pd.DataFrame, y: np.ndarray, reference: lgb.Dataset | None = None) -> lgb.Dataset:
    categorical = [c for c in x.columns if c == spec.COUNTRY]
    return lgb.Dataset(x, label=y, categorical_feature=categorical, reference=reference, free_raw_data=True)


def best_of(candidates: list[Choice]) -> Choice:
    """Lowest log loss; ties: fewer iterations, fewer leaves, larger leaves, stronger penalty, fewer features."""
    return min(candidates, key=lambda c: (c.log_loss, c.iterations, c.num_leaves, -c.min_data_in_leaf,
                                          -c.lambda_l2, c.feature_fraction))


def tune(frame: pd.DataFrame, y: np.ndarray, design: Design, split: spec.Split, settings: spec.Settings) -> Choice:
    """Every combination runs `max_iterations` on each fold, without early stopping; the pair
    (combination, iterations) with the lowest log loss over the pooled test rows is kept."""
    folds = []
    for train_years, test_year in split.folds:
        train = training_rows(frame, y, train_years, split)
        test = training_rows(frame, y, (test_year,), split)
        folds.append((design.matrix(frame, train, train_years), y[train],
                      design.matrix(frame, test, train_years), y[test]))
    total_rows = sum(len(f[3]) for f in folds)
    candidates = []
    for combo in grid(settings):
        total = np.zeros(settings.max_iterations)
        for x_train, y_train, x_test, y_test in folds:
            train_set = _dataset(x_train, y_train)
            history: dict = {}
            lgb.train({**parameters(combo, settings, settings.tuning_seed), "metric": "binary_logloss"},
                      train_set, num_boost_round=settings.max_iterations,
                      valid_sets=[_dataset(x_test, y_test, reference=train_set)], valid_names=["test"],
                      callbacks=[lgb.record_evaluation(history)])
            curve = np.asarray(history["test"]["binary_logloss"])
            # LightGBM stops by itself when no split is possible any more: the loss then stays flat
            curve = np.pad(curve, (0, settings.max_iterations - len(curve)), mode="edge")
            total += len(y_test) * curve
        mean = total / total_rows
        k = int(np.argmin(mean))  # first occurrence: the fewest iterations
        candidates.append(Choice(int(combo["num_leaves"]), int(combo["min_data_in_leaf"]), float(combo["lambda_l2"]),
                                 float(combo["feature_fraction"]), k + 1, float(mean[k]),
                                 k + 1 == settings.max_iterations))
    return best_of(candidates)


def fit_models(x: pd.DataFrame, y: np.ndarray, choice: Choice, settings: spec.Settings,
               seeds: Iterable[int] | None = None) -> list[lgb.Booster]:
    seeds = settings.seeds if seeds is None else seeds
    return [lgb.train(parameters(choice.combo, settings, seed), _dataset(x, y), num_boost_round=choice.iterations)
            for seed in seeds]


def predict(models: list[lgb.Booster], x: pd.DataFrame) -> np.ndarray:
    """Mean of the probabilities of the seeded models, without recalibration."""
    return np.mean([m.predict(x) for m in models], axis=0)


def fit_predict(frame: pd.DataFrame, y: np.ndarray, design: Design, split: spec.Split, train_years: Iterable[int],
                score_rows: np.ndarray, choice: Choice, settings: spec.Settings,
                seeds: Iterable[int] | None = None) -> np.ndarray:
    """Fit on the rows of `train_years`, score `score_rows` (their labels are never read)."""
    train_years = tuple(train_years)
    train = training_rows(frame, y, train_years, split)
    models = fit_models(design.matrix(frame, train, train_years), y[train], choice, settings, seeds)
    return predict(models, design.matrix(frame, score_rows, train_years))
