"""Declared exploratory analyses E1 to E6 (section 11). Reported whatever the verdict, never
reopening it. A difference is called observed only when its 95 % block bootstrap interval
excludes zero; no correction for multiple comparisons, no causal reading.

E2 (folds), E3 and E4 use the exploratory folds of the split (test years 2022 and 2023 at
the holdout): models fitted on the earlier years only, retained settings, all seeds.
E1, E2 (holdout), E5 and E6 use the evaluated years and run inside the program.
"""

from __future__ import annotations

from dataclasses import dataclass

import common
import m00_spec as spec
import m01_features as features
import m03_model as model
import m04_metrics as metrics
import m05_holdout as holdout
import m06_pipeline as pipeline
import numpy as np
import pandas as pd

E2_PAIRS = (("full_pp", "full"), ("b2_pp", "b2"), ("b4_pp", "b4"))


def excludes_zero(low: float, high: float) -> bool:
    return bool(low > 0 or high < 0)


def bootstrap_of(rows: pd.DataFrame, settings: spec.Settings) -> metrics.BlockBootstrap:
    keys = metrics.block_keys(rows["date"], rows["country_key"])
    return metrics.BlockBootstrap(keys, settings.replicates, settings.bootstrap_seed)


@dataclass
class Folds:
    """Models of the exploratory folds, and their predictions on the pooled test rows."""

    rows: np.ndarray
    models: dict[tuple[str, int], list]  # (model, test year) -> seeded boosters
    predictions: dict[str, np.ndarray]


def fit_folds(assembly: features.Assembly, run: pipeline.TargetRun, names: list[str], split: spec.Split,
              settings: spec.Settings) -> Folds:
    frame = assembly.frame
    y = frame[run.target].to_numpy(dtype="float64")
    out = Folds(np.array([], dtype="int64"), {}, {n: np.array([]) for n in (*names, "b0")})
    for train_years, test_year in split.folds[-spec.EXPLORATORY_FOLDS:]:
        train = model.training_rows(frame, y, train_years, split)
        test = model.training_rows(frame, y, (test_year,), split)
        out.rows = np.concatenate([out.rows, test])
        out.predictions["b0"] = np.concatenate([out.predictions["b0"], np.full(len(test), y[train].mean())])
        for name in names:
            design = run.designs[name]
            boosters = model.fit_models(design.matrix(frame, train, train_years), y[train], run.choices[name], settings)
            out.models[name, test_year] = boosters
            p = model.predict(boosters, design.matrix(frame, test, train_years))
            out.predictions[name] = np.concatenate([out.predictions[name], p])
    return out


# ---------------------------------------------------------------- E1, E5, E6 on the evaluated years
def e1(rows: pd.DataFrame, y: np.ndarray, p: dict[str, np.ndarray], settings: spec.Settings) -> pd.DataFrame:
    """Better than the FWI alone? G of the full model and of B2 against B1."""
    boot = bootstrap_of(rows, settings)
    out = []
    for name in ("full", "b2"):
        low, high = metrics.interval(metrics.gain_replicates(boot, p, y, name, ("b1",)))
        out.append({"model": name, "reference": "b1", "gain": metrics.gain(p, y, name, ("b1",)), "low": low,
                    "high": high, "observed": excludes_zero(low, high)})
    return pd.DataFrame(out)


def e2(rows: pd.DataFrame, y: np.ndarray, p: dict[str, np.ndarray], settings: spec.Settings,
       data: str) -> pd.DataFrame:
    """Skill gained when the J+1 and J+2 columns are added, in points of Brier skill."""
    boot = bootstrap_of(rows, settings)
    out = []
    for with_lead, without in E2_PAIRS:
        if with_lead not in p:
            continue
        bs = boot.means(metrics.squared_errors(p, y, [with_lead, without, "b0"]))
        samples = 100 * (bs[:, 1] - bs[:, 0]) / bs[:, 2]
        point = 100 * (metrics.brier(p[without], y) - metrics.brier(p[with_lead], y)) / metrics.brier(p["b0"], y)
        low, high = metrics.interval(samples)
        out.append({"data": data, "with": with_lead, "without": without, "skill_points": point, "low": low,
                    "high": high, "observed": excludes_zero(low, high)})
    return pd.DataFrame(out)


def e5(rows: pd.DataFrame, y: np.ndarray, p: dict[str, np.ndarray], analysis: spec.Analysis,
       settings: spec.Settings, minimum: int = 10) -> pd.DataFrame:
    """G and Brier skill of the countries with at least `minimum` large fires."""
    country = rows["country_key"].to_numpy()
    out = []
    for code in sorted(np.unique(country)):
        sel = country == code
        if y[sel].sum() < minimum:
            continue
        part = {n: v[sel] for n, v in p.items()}
        boot = bootstrap_of(rows[sel], settings)
        low, high = metrics.interval(metrics.gain_replicates(boot, part, y[sel], analysis.model, analysis.references))
        bs = boot.means(metrics.squared_errors(part, y[sel], [analysis.model, "b0"]))
        skill_low, skill_high = metrics.interval(1 - bs[:, 0] / bs[:, 1])
        out.append({
            "country": code, "fires": int(sel.sum()), "positives": int(y[sel].sum()),
            "gain": metrics.gain(part, y[sel], analysis.model, analysis.references), "gain_low": low,
            "gain_high": high,
            "skill": metrics.skill(metrics.brier(part[analysis.model], y[sel]), metrics.brier(part["b0"], y[sel])),
            "skill_low": skill_low, "skill_high": skill_high,
            "reading": "écart non nul sans correction pour comparaisons multiples" if excludes_zero(low, high)
            else "non établi",
        })
    return pd.DataFrame(out)


def e6(y: np.ndarray, p: dict[str, np.ndarray], names: tuple[str, ...]) -> pd.DataFrame:
    """Share of the large fires among the 10 % of fires with the highest predicted risk."""
    return pd.DataFrame([{"model": n, **metrics.top_share(p[n], y)} for n in names])


# ---------------------------------------------------------------- E3, E4 on the folds
def family_columns(columns: list[str]) -> dict[str, list[str]]:
    out = {family: [c for c in members if c in columns] for family, members in spec.FAMILIES.items()}
    return {family: members for family, members in out.items() if members}


def _family_row(rows: pd.DataFrame, difference: np.ndarray, base: np.ndarray, settings: spec.Settings,
                label: str, family: str) -> dict:
    low, high = metrics.interval(bootstrap_of(rows, settings).means(difference))
    years = rows["year"].to_numpy()
    by_year = {int(a): float(difference[years == a].mean()) for a in np.unique(years)}
    same_sign = len({np.sign(v) for v in by_year.values()}) == 1
    observed = excludes_zero(low, high) and (label == "ablation" or same_sign)
    return {"analysis": label, "family": family, "brier_increase": float(difference.mean()), "low": low,
            "high": high, "relative_increase": float(difference.mean() / base.mean()),
            **{f"increase_{a}": v for a, v in by_year.items()}, "observed": observed}


def e3(assembly: features.Assembly, run: pipeline.TargetRun, folds: Folds, split: spec.Split,
       settings: spec.Settings) -> pd.DataFrame:
    """Grouped permutation importance: the columns of a family shuffled together inside each
    year x country group, 20 times; increase of the squared error per fire, averaged."""
    frame = assembly.frame
    design = run.designs["full"]
    y = frame[run.target].to_numpy(dtype="float64")
    families = family_columns(design.columns)
    loss = {family: [] for family in families}
    base_loss = []
    for train_years, test_year in split.folds[-spec.EXPLORATORY_FOLDS:]:
        test = model.training_rows(frame, y, (test_year,), split)
        x = design.matrix(frame, test, train_years)
        boosters = folds.models["full", test_year]
        base = (model.predict(boosters, x) - y[test]) ** 2
        base_loss.append(base)
        group = frame["group"].to_numpy()[test]
        members = [np.flatnonzero(group == g) for g in common.EUROPE_GROUPS]
        rng = np.random.default_rng(settings.permutation_seed)
        shuffles = []  # the same draws for every family
        for _ in range(settings.permutations):
            order = np.arange(len(test))
            for inside in members:
                order[inside] = rng.permutation(inside)
            shuffles.append(order)
        for family, columns in families.items():
            total = np.zeros(len(test))
            for order in shuffles:
                shuffled = x.copy()
                shuffled[columns] = x[columns].to_numpy()[order]
                shuffled = shuffled.astype(x.dtypes.to_dict())
                total += (model.predict(boosters, shuffled) - y[test]) ** 2
            loss[family].append(total / settings.permutations - base)
    rows = frame.iloc[folds.rows]
    base_all = np.concatenate(base_loss)
    return pd.DataFrame([_family_row(rows, np.concatenate(v), base_all, settings, "permutation", family)
                         for family, v in loss.items()])


def e4(assembly: features.Assembly, run: pipeline.TargetRun, folds: Folds, split: spec.Split,
       settings: spec.Settings) -> pd.DataFrame:
    """Ablation: each family removed, refit with the settings of the full model."""
    frame = assembly.frame
    design = run.designs["full"]
    y = frame[run.target].to_numpy(dtype="float64")
    rows = frame.iloc[folds.rows]
    base = (folds.predictions["full"] - y[folds.rows]) ** 2
    out = []
    for family, columns in family_columns(design.columns).items():
        reduced = model.Design(f"full without {family}", [c for c in design.columns if c not in columns])
        parts = []
        for train_years, test_year in split.folds[-spec.EXPLORATORY_FOLDS:]:
            test = model.training_rows(frame, y, (test_year,), split)
            p = model.fit_predict(frame, y, reduced, split, train_years, test, run.choices["full"], settings)
            parts.append((p - y[test]) ** 2)
        out.append(_family_row(rows, np.concatenate(parts) - base, base, settings, "ablation", family))
    return pd.DataFrame(out)


def run_all(assembly: features.Assembly, predictions: pipeline.Predictions, split: spec.Split,
            settings: spec.Settings, token: holdout.Token | None = None) -> dict[str, pd.DataFrame]:
    """Every declared analysis of one run of the program, on the main target."""
    holdout.require_open(split.eval_years, token)
    frame = assembly.frame
    run = predictions.targets[spec.MAIN_TARGET]
    y = frame[spec.MAIN_TARGET].to_numpy(dtype="float64")
    eval_rows = frame.iloc[predictions.eval_rows]
    truth = y[predictions.eval_rows]
    p = dict(run.predictions)
    p["b0"] = np.full(len(truth), predictions.base_rates[spec.MAIN_TARGET, "all"])
    names = [n for pair in E2_PAIRS for n in pair if n in run.designs]
    folds = fit_folds(assembly, run, list(dict.fromkeys(["full", *names])), split, settings)
    fold_rows = frame.iloc[folds.rows]
    return {
        "exploratory_e1.csv": e1(eval_rows, truth, p, settings),
        "exploratory_e2.csv": pd.concat([
            e2(fold_rows, y[folds.rows], folds.predictions, settings, "folds"),
            e2(eval_rows, truth, p, settings, "evaluated years"),
        ], ignore_index=True),
        "exploratory_e3.csv": e3(assembly, run, folds, split, settings),
        "exploratory_e4.csv": e4(assembly, run, folds, split, settings),
        "exploratory_e5.csv": e5(eval_rows, truth, p, spec.ANALYSES["main"], settings),
        "exploratory_e6.csv": e6(truth, p, ("full", "b2", "b3", "b4")),
    }
