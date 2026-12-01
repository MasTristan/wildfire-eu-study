"""The whole program of the escalation question: rehearsal on 2022-2023, then the single pass.

Both fit models on the real target, so both refuse to start before the checks of
section 2 are recorded and the data manifest matches (C8). The pass also needs the
explicit flag, a clean pushed tree and a finished rehearsal, and refuses to run twice.
Metrics are written and shown only at the very end.

    uv run python notebooks/escalation/m08_run.py rehearsal
    uv run python notebooks/escalation/m08_run.py pass --single-pass
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import common
import m00_spec as spec
import m01_features as features
import m02_references as references
import m04_metrics as metrics
import m05_holdout as holdout
import m06_pipeline as pipeline
import m07_exploratory as exploratory
import m09_pretraining as pretraining
import numpy as np
import pandas as pd
from m00_spec import require

REHEARSAL_DIR = common.OUT / "rehearsal"
EXPLORATORY_LOG = common.OUT.parent / "EXPLORATORY.md"
CALIBRATED = ("b2", "b3", "b4")
LIMITS = (
    "résultat conditionnel à l'atteinte de 30 ha",
    "rétrospectif : réanalyse, météo et FWI du jour J supposés connus",
    "position et variables locales tirées du centroïde du périmètre final",
    "`FIREDATE` incertaine (première détection le lendemain dans 10,5 % des cas contrôlés, sur 2019-2023 ; "
    "2018 non contrôlé)",
    "occupation du sol manquante en Turquie (10,3 % des feux de 2018-2023, 15,8 % de 2024-2025, avec 1 feu moldave)",
    "maturité inégale des étiquettes (périmètres 2016-2021 retraités en bloc plus tard, 2024-2025 récents)",
    "effort de cartographie variable par pays et par an",
    "Ukraine, Russie, Afrique du Nord et Levant hors champ",
    "deux années de test",
    "feux groupés dans le temps et l'espace",
    "millésimes statiques estimés après coup par leurs producteurs",
)


@dataclass
class Report:
    tables: dict[str, pd.DataFrame]
    verdict: metrics.Verdict
    text: str

    def writers(self) -> dict[str, Callable[[Path], object]]:
        def csv(table: pd.DataFrame) -> Callable[[Path], object]:
            return lambda path: table.to_csv(path, index=False, lineterminator="\n", float_format="%.10g")

        def text(content: str) -> Callable[[Path], object]:
            return lambda path: path.write_text(content, encoding="utf-8", newline="\n")

        out = {name: csv(table) for name, table in self.tables.items() if name.endswith(".csv")}
        out["predictions.parquet"] = lambda path: self.tables["predictions"].to_parquet(path, index=False)
        out["verdict.json"] = text(json.dumps(asdict(self.verdict), indent=1, ensure_ascii=False) + "\n")
        out["verdict.md"] = text(self.text)
        return out


def _with_eval_target(frame: pd.DataFrame, rows: np.ndarray, values: np.ndarray | float) -> pd.DataFrame:
    out = frame.copy()
    for k, name in enumerate(spec.TARGET_HA):
        column = out[name].to_numpy(copy=True)
        column[rows] = values if np.isscalar(values) else np.asarray(values)[:, k]
        out[name] = column
    return out


def checked_predictions(assembly: features.Assembly, split: spec.Split, settings: spec.Settings,
                        analyses: list[spec.Analysis], token: holdout.Token | None,
                        log: pipeline.Log) -> pipeline.Predictions:
    """C6: the raw predictions are identical with the evaluated target removed or permuted."""
    frame = assembly.frame
    rows = np.flatnonzero(frame["year"].isin(split.eval_years).to_numpy())
    truth = frame[list(spec.TARGET_HA)].to_numpy()[rows]
    require(len(rows) > 0 and bool(np.isfinite(truth).all()), "C4: the evaluated target is unreadable")
    order = np.random.default_rng(settings.permutation_seed).permutation(len(rows))
    log("predictions, evaluated target removed")
    removed = replace(assembly, frame=_with_eval_target(frame, rows, np.nan))
    first = pipeline.predict_all(removed, split, settings, analyses, token, log)
    log("C6: predictions again, evaluated target permuted")
    permuted = replace(assembly, frame=_with_eval_target(frame, rows, truth[order]))
    second = pipeline.predict_all(permuted, split, settings, analyses, token, log)
    require(pipeline.same_predictions(first, second), "C6: predictions depend on the evaluated target")
    return first


def calibration_tables(y: np.ndarray, p: dict[str, np.ndarray],
                       analysis: spec.Analysis) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    names = (analysis.model, *CALIBRATED)
    decomposition = pd.DataFrame([{"model": n, **metrics.brier_decomposition(p[n], y)} for n in names])
    recalibrated = {n: metrics.recalibrate_intercept(p[n], y) for n in names}
    raw = metrics.gain(p, y, analysis.model, analysis.references)
    after = metrics.gain(recalibrated, y, analysis.model, CALIBRATED)
    bins = pd.concat([metrics.reliability(p[n], y).assign(model=n)
                      for n in (analysis.model, *analysis.references, *analysis.readings)], ignore_index=True)
    return decomposition, bins, raw, after


def run_program(assembly: features.Assembly, split: spec.Split, settings: spec.Settings,
                token: holdout.Token | None = None, log: pipeline.Log = pipeline.quiet,
                analyses: Iterable[str] | None = None, with_exploratory: bool = True) -> Report:
    holdout.require_open(split.eval_years, token)
    chosen = pipeline.available_analyses(assembly, analyses)
    require({"main", "j1", "ns"} <= {a.name for a in chosen}, "the verdict needs the main, J-1 and NS analyses")
    frame = assembly.frame
    predictions = checked_predictions(assembly, split, settings, chosen, token, log)
    log("C7: permuted training labels")
    main_run = predictions.targets[spec.MAIN_TARGET]
    permuted_skill = pipeline.permuted_label_skill(assembly, main_run, "full", split, settings)
    require(permuted_skill < spec.PERMUTED_SKILL_LIMIT,
            f"C7: skill {permuted_skill:.4f} on the folds with permuted training labels")

    log("scores")
    eval_rows = predictions.eval_rows
    rows = frame.iloc[eval_rows]
    scored: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for a in chosen:
        scored[a.name] = pipeline.evaluate(rows, frame[a.target].to_numpy()[eval_rows],
                                           predictions.targets[a.target].predictions, a,
                                           predictions.base_rates[a.target, "all"], settings, token)
    sensitivities = []
    for name, config in spec.SENSITIVITIES.items():
        if "not_run" in config:
            sensitivities.append({"sensitivity": name, "status": config["not_run"]})
            continue
        if config["analysis"] not in scored:
            sensitivities.append({"sensitivity": name, "status": "variante non faite : colonnes absentes"})
            continue
        a = spec.ANALYSES[config["analysis"]]
        if "subset" in config:
            keep = predictions.subsets[config["subset"]][eval_rows]
            run = predictions.targets[a.target]
            part = pipeline.evaluate(rows[keep], frame[a.target].to_numpy()[eval_rows][keep],
                                     {n: p[keep] for n, p in run.predictions.items()}, a,
                                     predictions.base_rates[a.target, config["subset"]], settings, token, label=name)
            scored[name] = part
        else:
            part = scored[a.name]
        pooled = part[1].set_index("scope").loc["pooled"].to_dict()
        pooled.pop("analysis")
        if config.get("blocks") == "week":
            pooled["low_week_country"] = pooled["high_week_country"] = np.nan
        sensitivities.append({"sensitivity": name, "status": "faite", **pooled})

    main = spec.ANALYSES["main"]
    truth = frame[main.target].to_numpy()[eval_rows]
    p = dict(main_run.predictions)
    decomposition, bins, raw_gain, recalibrated_gain = calibration_tables(truth, p, main)
    criterion = pipeline.criterion_input(*scored["main"], main)
    gain_of = {n: float(scored[n][1].set_index("scope").loc["pooled", "gain"]) for n in ("ns", "j1")}
    verdict = metrics.verdict_a(criterion, gain_of["ns"], gain_of["j1"])
    coverage = features.holdout_coverage(
        frame, split.fit_years, split.eval_years,
        [c for c in spec.FEATURE_SETS["full_pp"] if c not in assembly.absences])
    tuning = pd.DataFrame([{"target": t, "model": n, **asdict(c)}
                           for t, run in predictions.targets.items() for n, c in run.choices.items()])
    b3 = pd.concat([run.b3_table.assign(target=t, chosen=(run.b3_table[["radius_km", "weight"]] == run.b3).all(axis=1))
                    for t, run in predictions.targets.items() if run.b3_table is not None], ignore_index=True)
    fit = frame["year"].isin(split.fit_years).to_numpy()
    fwi_j = frame[spec.B1_COLUMNS["b1"]].to_numpy()
    tables = {
        "metrics.csv": pd.concat([m for m, _ in scored.values()], ignore_index=True),
        "gains.csv": pd.concat([g for _, g in scored.values()], ignore_index=True),
        "sensitivities.csv": pd.DataFrame(sensitivities),
        "calibration_decomposition.csv": decomposition,
        "calibration_recalibrated.csv": pd.DataFrame([{"gain_raw": raw_gain, "gain_recalibrated": recalibrated_gain}]),
        "reliability.csv": bins,
        "tuning.csv": tuning,
        "b3_grid.csv": b3,
        "danger_classes.csv": references.danger_class_rates(fwi_j[fit], frame[main.target].to_numpy()[fit]),
        "coverage.csv": coverage,
        "checks.csv": pd.DataFrame([{"check": "C7", "permuted_label_skill": permuted_skill}]),
        "predictions": pd.DataFrame({
            "fire_id": rows["fire_id"].to_numpy(),
            **{f"{t}__{n}": v for t, run in predictions.targets.items() for n, v in run.predictions.items()},
        }),
    }
    if with_exploratory:
        log("exploratory analyses")
        tables.update(exploratory.run_all(assembly, predictions, split, settings, token))
    text = verdict_text(assembly, split, criterion, verdict, scored, tables, raw_gain, recalibrated_gain, token)
    return Report(tables, verdict, text)


def verdict_text(assembly: features.Assembly, split: spec.Split, c: metrics.CriterionInput, verdict: metrics.Verdict,
                 scored: dict, tables: dict, raw_gain: float, recalibrated_gain: float,
                 token: holdout.Token | None) -> str:
    final = split.name == spec.HOLDOUT_SPLIT.name
    title = "Escalade : verdict du passage unique" if final else \
        "Escalade : répétition à blanc sur un pseudo-holdout (ce n'est pas un verdict)"
    evaluated = "-".join(str(a) for a in (split.eval_years[0], split.eval_years[-1]))
    lines = [
        f"# {title}", "",
        "Question conditionnelle et rétrospective : parmi les feux cartographiés par EFFIS qui ont atteint 30 ha, "
        "en Europe et en Turquie (Ukraine et Russie exclues), avec la météo réanalysée jusqu'au jour J.", "",
        f"**{verdict.headline}**", "",
        f"G réuni sur {evaluated} : {c.gain:.4f}.", "",
        "| Bootstrap | Borne basse | Borne haute |", "|---|---|---|",
        f"| semaine ISO x pays | {c.low_week_country:.4f} | {c.high_week_country:.4f} |",
        f"| semaine ISO (S5) | {c.low_week:.4f} | {c.high_week:.4f} |", "",
        "| Année | G | Borne basse (semaine x pays) |", "|---|---|---|",
        *[f"| {a} | {g:.4f} | {c.low_by_year[a]:.4f} |" for a, g in c.gain_by_year.items()], "",
        f"Brier du modèle {c.brier_model:.5f}, de B0 {c.brier_b0:.5f}.", "",
        "| Condition | Tenue |", "|---|---|",
        *[f"| {k} | {'oui' if ok else 'non'} |" for k, ok in verdict.conditions.items()], "",
        f"Formulation B, en lecture, sans effet sur le verdict : "
        f"{'atteinte' if metrics.formulation_b(c) else 'non atteinte'}.", "",
    ]
    sentence = metrics.calibration_sentence(raw_gain, recalibrated_gain)
    if sentence:
        lines += [sentence, ""]
    variants = {n: float(scored[n][1].set_index("scope").loc["pooled", "gain"]) for n in ("ns", "j1", "pp")
                if n in scored}
    lines += [f"G des variantes : NS {variants['ns']:.4f}, J-1 {variants['j1']:.4f}"
              + (f", PP (limite haute rétrospective) {variants['pp']:.4f}." if "pp" in variants
                 else ". PP non faite : colonnes de J+1 ou J+2 absentes."), ""]
    lines += ["## Données et déroulement", ""]
    lines += [f"- Colonne absente : `{name}` ({why})." for name, why in assembly.absences.items()] or \
             ["- Aucune colonne absente."]
    beyond = tables["coverage.csv"].query("beyond_tolerance")
    lines += [f"- `{r.column}` manque sur {r.eval_share:.1%} des feux évalués contre {r.fit_share:.1%} "
              f"des années d'ajustement." for r in beyond.itertuples()]
    bound = tables["tuning.csv"].query("bound_reached")
    lines += [f"- Borne d'itérations atteinte : {r.model} ({r.target})." for r in bound.itertuples()]
    lines += [f"- S4 : {spec.SENSITIVITIES['S4']['not_run']}."]
    if token is not None and token.attempts > 1:
        lines += [f"- Passage relancé après un arrêt antérieur à toute métrique ({token.attempts} démarrages)."]
    lines += ["", "## Limites", "", *[f"- {limit}" for limit in LIMITS], ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("rehearsal", "pass"))
    parser.add_argument("--single-pass", action="store_true", help="open the 2024-2025 holdout, once")
    args = parser.parse_args()

    token = None
    if args.mode == "pass":
        def preflight() -> str:
            pretraining.prerequisites((EXPLORATORY_LOG, REHEARSAL_DIR / "verdict.md"))
            return holdout.pushed_commit()

        token = holdout.open_single_pass(args.single_pass, preflight)
        split = spec.HOLDOUT_SPLIT
    else:
        if args.single_pass:
            parser.error("--single-pass only goes with pass")
        pretraining.prerequisites()
        split = spec.REHEARSAL_SPLIT

    population = features.load_population(token)
    features.check_counts(population, ("train", "valid", "holdout") if token else ("train", "valid"))
    assembly = features.load_assembly(population)
    report = run_program(assembly, split, spec.PROTOCOL_SETTINGS, token,
                         log=lambda message: print(message, flush=True))
    if token is not None:
        out = holdout.seal(token, report.writers())
    else:
        out = REHEARSAL_DIR
        out.mkdir(parents=True, exist_ok=True)
        for name, write in report.writers().items():
            write(out / name)
    print(report.text)
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
