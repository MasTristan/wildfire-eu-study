"""Predictions of every model and reference on the evaluated years, and their scores.

`predict_all` fits on the fit years of a split and never reads a label of the
evaluated years (check C6 reruns it with those labels removed or permuted).
`evaluate` is the only place where predictions meet the evaluated target.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import m00_spec as spec
import m01_features as features
import m02_references as references
import m03_model as model
import m04_metrics as metrics
import m05_holdout as holdout
import numpy as np
import pandas as pd
from m00_spec import require
from sklearn.neighbors import BallTree

Log = Callable[[str], None]


def quiet(message: str) -> None:
    pass


@dataclass
class TargetRun:
    target: str
    predictions: dict[str, np.ndarray]  # model -> probabilities on the evaluated rows
    choices: dict[str, model.Choice]
    designs: dict[str, model.Design]
    b3: tuple[float, float] | None
    b3_table: pd.DataFrame | None


@dataclass
class Predictions:
    eval_rows: np.ndarray  # positions of the evaluated rows in the assembled frame
    targets: dict[str, TargetRun]
    base_rates: dict[tuple[str, str], float]  # (target, subset) -> B0, from the fit years
    subsets: dict[str, np.ndarray]  # subset -> mask over the whole frame
    neighbours: references.Neighbours


def available_analyses(assembly: features.Assembly, names: Iterable[str] | None = None) -> list[spec.Analysis]:
    chosen = [spec.ANALYSES[n] for n in (names if names is not None else spec.ANALYSES)]
    return [a for a in chosen if a.name != "pp" or assembly.pp_available]


def models_for(target: str, analyses: Iterable[spec.Analysis]) -> list[str]:
    """Every model and reference the analyses of a target need, B3 first because B4 uses its settings."""
    wanted: list[str] = []
    for a in analyses:
        if a.target == target:
            wanted += [m for m in (*a.references, *a.readings, a.model) if m not in wanted]
    return sorted(wanted, key=lambda m: (m != "b3",))


def isolated(frame: pd.DataFrame, radius_km: float, days: int = spec.ISOLATION_DAYS) -> np.ndarray:
    """S3: no other population fire within the radius whose date lies between J-7 and J."""
    points = np.radians(frame[["lat", "lon"]].to_numpy(dtype="float64"))
    day = frame["date"].to_numpy().astype("datetime64[D]").astype("int64")
    found = BallTree(points, metric="haversine").query_radius(points, r=radius_km / spec.EARTH_RADIUS_KM)
    lengths = np.fromiter((len(f) for f in found), dtype="int64", count=len(frame))
    fire = np.repeat(np.arange(len(frame)), lengths)
    other = np.concatenate(found).astype("int64")
    age = day[fire] - day[other]
    near = (fire != other) & (age >= 0) & (age <= days)
    return np.bincount(fire[near], minlength=len(frame)) == 0


def subset_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Rows of the sensitivities S2, S3 and S6; the neighbourhood selects fires, it is never a variable."""
    out = {
        "all": np.ones(len(frame), dtype=bool),
        "june_september": frame["date"].dt.month.isin(spec.SUMMER_MONTHS).to_numpy(),
        "without_turkey": (frame["country_key"] != "TR").to_numpy(),
    }
    for radius in spec.ISOLATION_RADII_KM:
        out[f"isolated_{radius}km"] = isolated(frame, radius)
    return out


def climatology(hood: references.Neighbours, y: np.ndarray, radius: float,
                weight: float) -> Callable[[tuple[int, ...]], np.ndarray]:
    cache: dict[tuple[int, ...], np.ndarray] = {}

    def score(pool_years: tuple[int, ...]) -> np.ndarray:
        if pool_years not in cache:
            cache[pool_years] = references.b3_scores(hood, y, pool_years, radius, weight)
        return cache[pool_years]

    return score


def run_target(assembly: features.Assembly, target: str, names: list[str], split: spec.Split,
               settings: spec.Settings, hood: references.Neighbours, log: Log = quiet) -> TargetRun:
    frame = assembly.frame
    y = frame[target].to_numpy(dtype="float64")
    eval_rows = np.flatnonzero(frame["year"].isin(split.eval_years).to_numpy())
    fit_rows = model.training_rows(frame, y, split.fit_years, split)
    run = TargetRun(target, {}, {}, {}, None, None)
    if any(n == "b3" or n.startswith("b4") for n in names):
        radius, weight, table = references.choose_b3(hood, y, split, settings)
        run.b3, run.b3_table = (radius, weight), table
    for name in names:
        log(f"  {target} {name}")
        if name in spec.B1_COLUMNS:
            column = spec.B1_COLUMNS[name]
            require(column not in assembly.absences, f"B1: {column} is absent")
            fwi = frame[column].to_numpy(dtype="float64")
            run.predictions[name] = references.b1_predict(fwi[fit_rows], y[fit_rows], fwi[eval_rows])
            continue
        if name == "b3":
            assert run.b3 is not None
            run.predictions[name] = references.b3_scores(hood, y, split.fit_years, *run.b3)[eval_rows]
            continue
        design = model.Design(name, features.model_columns(name, assembly.absences))
        if name.startswith("b4"):
            assert run.b3 is not None
            design.climatology = climatology(hood, y, *run.b3)
        choice = model.tune(frame, y, design, split, settings)
        run.designs[name], run.choices[name] = design, choice
        run.predictions[name] = model.fit_predict(frame, y, design, split, split.fit_years, eval_rows, choice,
                                                  settings)
    return run


def predict_all(assembly: features.Assembly, split: spec.Split, settings: spec.Settings,
                analyses: list[spec.Analysis], token: holdout.Token | None = None, log: Log = quiet) -> Predictions:
    holdout.require_open(split.eval_years, token)
    frame = assembly.frame
    hood = references.Neighbours(frame, settings.b3_radii_km)
    subsets = subset_masks(frame)
    in_fit = frame["year"].isin(split.fit_years).to_numpy()
    targets, base_rates = {}, {}
    for target in dict.fromkeys(a.target for a in analyses):
        targets[target] = run_target(assembly, target, models_for(target, analyses), split, settings, hood, log)
        y = frame[target].to_numpy(dtype="float64")
        for name, mask in subsets.items():
            rows = mask & in_fit
            base_rates[target, name] = references.base_rate(y[rows]) if rows.any() else float("nan")
    eval_rows = np.flatnonzero(frame["year"].isin(split.eval_years).to_numpy())
    return Predictions(eval_rows, targets, base_rates, subsets, hood)


def same_predictions(a: Predictions, b: Predictions) -> bool:
    if set(a.targets) != set(b.targets) or set(a.base_rates) != set(b.base_rates):
        return False
    for target, run in a.targets.items():
        other = b.targets[target]
        if run.choices != other.choices or run.b3 != other.b3 or set(run.predictions) != set(other.predictions):
            return False
        if not all(np.array_equal(p, other.predictions[n]) for n, p in run.predictions.items()):
            return False
    return all(np.array_equal(v, b.base_rates[k], equal_nan=True) for k, v in a.base_rates.items())


# ---------------------------------------------------------------- scores
def scopes(years: np.ndarray) -> dict[str, np.ndarray]:
    out = {"pooled": np.ones(len(years), dtype=bool)}
    for a in np.unique(years):
        out[str(int(a))] = years == a
    return out


def evaluate(rows: pd.DataFrame, y: np.ndarray, predictions: Mapping[str, np.ndarray], analysis: spec.Analysis,
             base_rate: float, settings: spec.Settings, token: holdout.Token | None = None,
             label: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics per model and G with both block bootstraps, on the pooled rows and per year."""
    holdout.require_open(rows["year"].unique(), token)
    y = np.asarray(y, dtype="float64")
    require(len(rows) == len(y) and bool(np.isfinite(y).all()), "evaluation: unreadable target")
    label = label or analysis.name
    names = [analysis.model, *analysis.references, *analysis.readings]
    p = {n: np.asarray(predictions[n]) for n in names}
    p["b0"] = np.full(len(y), base_rate)
    metric_rows, gain_rows = [], []
    for scope, sel in scopes(rows["year"].to_numpy()).items():
        part = {n: v[sel] for n, v in p.items()}
        truth = y[sel]
        reference_brier = metrics.brier(part["b0"], truth)
        best_pr = max(metrics.pr_auc(part[r], truth) for r in analysis.references)
        for name in ["b0", *names]:
            bs = metrics.brier(part[name], truth)
            area = metrics.pr_auc(part[name], truth)
            metric_rows.append({
                "analysis": label, "scope": scope, "model": name, "fires": int(sel.sum()),
                "positives": int(truth.sum()), "brier": bs, "skill_vs_b0": metrics.skill(bs, reference_brier),
                "pr_auc": area, "pr_auc_minus_best_reference": area - best_pr,
                "observed_over_predicted": float(truth.sum() / part[name].sum()),
            })
        row = {"analysis": label, "scope": scope, "fires": int(sel.sum()), "positives": int(truth.sum()),
               "gain": metrics.gain(part, truth, analysis.model, analysis.references)}
        boots = {}
        for scheme in ("week_country", "week"):
            keys = metrics.block_keys(rows["date"][sel], rows["country_key"][sel], scheme)
            boots[scheme] = metrics.BlockBootstrap(keys, settings.replicates, settings.bootstrap_seed)
            samples = metrics.gain_replicates(boots[scheme], part, truth, analysis.model, analysis.references)
            row[f"low_{scheme}"], row[f"high_{scheme}"] = metrics.interval(samples)
            row[f"blocks_{scheme}"] = boots[scheme].blocks
        if "b5" in part:
            row["gain_vs_b5"] = metrics.gain(part, truth, analysis.model, ("b5",))
            samples = metrics.gain_replicates(boots["week_country"], part, truth, analysis.model, ("b5",))
            row["low_vs_b5"], row["high_vs_b5"] = metrics.interval(samples)
        gain_rows.append(row)
    return pd.DataFrame(metric_rows), pd.DataFrame(gain_rows)


def criterion_input(table_metrics: pd.DataFrame, table_gains: pd.DataFrame,
                    analysis: spec.Analysis) -> metrics.CriterionInput:
    g = table_gains.set_index("scope")
    m = table_metrics.set_index(["scope", "model"])
    years = [s for s in g.index if s != "pooled"]
    pooled = g.loc["pooled"]
    return metrics.CriterionInput(
        gain=float(pooled["gain"]), low_week_country=float(pooled["low_week_country"]),
        low_week=float(pooled["low_week"]), high_week_country=float(pooled["high_week_country"]),
        high_week=float(pooled["high_week"]),
        gain_by_year={int(a): float(g.loc[a, "gain"]) for a in years},
        low_by_year={int(a): float(g.loc[a, "low_week_country"]) for a in years},
        brier_model=float(m.loc[("pooled", analysis.model), "brier"]),
        brier_b0=float(m.loc[("pooled", "b0"), "brier"]),
        brier_model_by_year={int(a): float(m.loc[(a, analysis.model), "brier"]) for a in years},
        brier_b0_by_year={int(a): float(m.loc[(a, "b0"), "brier"]) for a in years},
    )


# ---------------------------------------------------------------- C7
def permuted_label_skill(assembly: features.Assembly, run: TargetRun, name: str, split: spec.Split,
                         settings: spec.Settings) -> float:
    """C7: Brier skill on the folds of a model fitted on permuted training labels (seed 42)."""
    frame = assembly.frame
    y = frame[run.target].to_numpy(dtype="float64")
    rng = np.random.default_rng(settings.permutation_seed)
    errors = reference = 0.0
    for train_years, test_year in split.folds:
        train = model.training_rows(frame, y, train_years, split)
        test = model.training_rows(frame, y, (test_year,), split)
        shuffled = y.copy()
        shuffled[train] = rng.permutation(y[train])
        p = model.fit_predict(frame, shuffled, run.designs[name], split, train_years, test, run.choices[name],
                              settings, seeds=(settings.tuning_seed,))
        errors += float(np.sum((p - y[test]) ** 2))
        reference += float(np.sum((y[train].mean() - y[test]) ** 2))
    return 1.0 - errors / reference
