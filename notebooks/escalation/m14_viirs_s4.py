"""Sensitivity S4, step 3: the models of the rolling folds score the same fires at two positions.

Fold models (training 2018-2020 -> 2021, 2018-2021 -> 2022, 2018-2022 -> 2023) are fitted on the
final-perimeter centroids and tuned by the procedure of section 5 on those three folds. Each
S4 fire of a test year is scored with its variables at the centroid, then at its VIIRS start
position (`pays` and the B3 score recomputed at the position; the B3 pool keeps the centroids
of the fit years). G is measured against the best of B2, B3 and B4 on the same fires and the
same positions. Only 2018-2023 targets are read; the holdout stays locked.

    uv run python notebooks/escalation/m14_viirs_s4.py tune
    uv run python notebooks/escalation/m14_viirs_s4.py score
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict

import common
import e01_weather_cds as cds
import m00_spec as spec
import m01_features as features
import m02_references as references
import m03_model as model
import m04_metrics as metrics
import m06_pipeline as pipeline
import m13_viirs_features as viirs
import numpy as np
import pandas as pd
from m00_spec import require
from sklearn.neighbors import BallTree

SPLIT = spec.HOLDOUT_SPLIT
TARGET = spec.MAIN_TARGET
MODELS = ("full", "b2", "b4")
REFERENCES = ("b2", "b3", "b4")
TUNING = common.OUT / "s4_tuning.csv"


def load_frame() -> features.Assembly:
    return features.load_assembly(features.load_population())


def designs(assembly: features.Assembly, hood: references.Neighbours, y: np.ndarray,
            b3: tuple[float, float]) -> dict[str, model.Design]:
    out = {name: model.Design(name, features.model_columns(name, assembly.absences)) for name in MODELS}
    out["b4"].climatology = pipeline.climatology(hood, y, *b3)
    return out


def tune() -> None:
    settings = spec.PROTOCOL_SETTINGS
    assembly = load_frame()
    frame = assembly.frame
    y = frame[TARGET].to_numpy(dtype="float64")
    hood = references.Neighbours(frame, settings.b3_radii_km)
    radius, weight, _ = references.choose_b3(hood, y, SPLIT, settings)
    rows = [{"model": "b3", "radius_km": radius, "weight": weight}]
    for name, design in designs(assembly, hood, y, (radius, weight)).items():
        print(f"tuning {name}", flush=True)
        rows.append({"model": name, **asdict(model.tune(frame, y, design, SPLIT, settings))})
    pd.DataFrame(rows).to_csv(TUNING, index=False, lineterminator="\n", float_format="%.10g")
    print(pd.DataFrame(rows).to_string())


def b3_at(frame: pd.DataFrame, y: np.ndarray, pool_years: tuple[int, ...], radius: float, weight: float,
          lat: np.ndarray, lon: np.ndarray, country: np.ndarray) -> np.ndarray:
    """B3 score of points that are not rows of the pool: (k + m p_c) / (n + m) over the pool fires."""
    pool = frame["year"].isin(pool_years).to_numpy()
    labels = y[pool]
    require(bool(np.isfinite(labels).all()), "C5: unreadable label in the B3 pool")
    codes = frame[spec.COUNTRY].to_numpy()[pool]
    n_country = np.bincount(codes, minlength=len(spec.COUNTRY_CODES)).astype("float64")
    k_country = np.bincount(codes, weights=labels, minlength=len(spec.COUNTRY_CODES))
    p_country = (k_country + spec.B3_PRIOR * labels.mean()) / (n_country + spec.B3_PRIOR)
    tree = BallTree(np.radians(frame.loc[pool, ["lat", "lon"]].to_numpy(dtype="float64")), metric="haversine")
    found = tree.query_radius(np.radians(np.column_stack([lat, lon])), r=radius / spec.EARTH_RADIUS_KM)
    n = np.fromiter((len(f) for f in found), dtype="float64", count=len(found))
    k = np.fromiter((labels[f].sum() for f in found), dtype="float64", count=len(found))
    return (k + weight * p_country[country]) / (n + weight)


def at_position(frame: pd.DataFrame, rows: np.ndarray, small: pd.DataFrame) -> pd.DataFrame:
    """The frame with the variables of the S4 rows replaced by those at the VIIRS position."""
    out = frame.copy()
    for column in small.columns:
        if column in ("fire_id", "date", "year", "country_key"):
            continue
        require(column in out.columns, f"S4: column {column} is not in the assembled frame")
        values = out[column].to_numpy(copy=True)
        values[rows] = small[column].to_numpy()
        out[column] = values
    return out


def score() -> None:
    settings = spec.PROTOCOL_SETTINGS
    assembly = load_frame()
    frame = assembly.frame
    y = frame[TARGET].to_numpy(dtype="float64")
    hood = references.Neighbours(frame, settings.b3_radii_km)
    tuning = pd.read_csv(TUNING).set_index("model")
    b3 = (float(tuning.loc["b3", "radius_km"]), float(tuning.loc["b3", "weight"]))
    choices = {n: model.Choice(int(r.num_leaves), int(r.min_data_in_leaf), float(r.lambda_l2),
                               float(r.feature_fraction), int(r.iterations), float(r.log_loss), bool(r.bound_reached))
               for n, r in tuning.loc[list(MODELS)].iterrows()}

    small = pd.read_parquet(viirs.FRAME)
    position = frame.reset_index().set_index("fire_id").loc[small["fire_id"], "index"].to_numpy()
    require(bool((frame["year"].to_numpy()[position] == small["year"].to_numpy()).all()), "S4: years differ")
    require(set(small["year"]) <= {y_ for _, y_ in SPLIT.folds}, "S4: a fire outside the test years of the folds")
    moved = at_position(frame, position, small)
    design = designs(assembly, hood, y, b3)

    pc: dict[str, list[np.ndarray]] = {n: [] for n in (*MODELS, "b3")}
    pv: dict[str, list[np.ndarray]] = {n: [] for n in (*MODELS, "b3")}
    selected: list[np.ndarray] = []
    for train_years, test_year in SPLIT.folds:
        test = position[small["year"].to_numpy() == test_year]
        selected.append(test)
        train = model.training_rows(frame, y, train_years, SPLIT)
        b3_centroid = references.b3_scores(hood, y, train_years, *b3)[test]
        check = b3_at(frame, y, train_years, *b3, frame["lat"].to_numpy()[test], frame["lon"].to_numpy()[test],
                      frame[spec.COUNTRY].to_numpy()[test])
        require(bool(np.allclose(check, b3_centroid, atol=1e-12, rtol=0)), "S4: B3 at a point differs from B3")
        b3_position = np.full(len(frame), np.nan)
        b3_position[test] = b3_at(frame, y, train_years, *b3, moved["lat"].to_numpy()[test],
                                  moved["lon"].to_numpy()[test], moved[spec.COUNTRY].to_numpy()[test])
        pc["b3"].append(b3_centroid)
        pv["b3"].append(b3_position[test])
        for name in MODELS:
            print(f"fold {test_year} {name}", flush=True)
            d = design[name]
            models = model.fit_models(d.matrix(frame, train, train_years), y[train], choices[name], settings)
            pc[name].append(model.predict(models, d.matrix(frame, test, train_years)))
            at = model.Design(name, d.columns, (lambda _years, s=b3_position: s) if name == "b4" else None)
            pv[name].append(model.predict(models, at.matrix(moved, test, train_years)))

    rows = np.concatenate(selected)
    truth = y[rows]
    require(bool(np.isfinite(truth).all()) and set(frame["year"].to_numpy()[rows]) <= set(spec.DEVELOPMENT_YEARS),
            "S4: unreadable target or a holdout year")
    preds = {"centroid": {n: np.concatenate(v) for n, v in pc.items()},
             "viirs": {n: np.concatenate(v) for n, v in pv.items()}}
    years = frame["year"].to_numpy()[rows]
    keys = metrics.block_keys(frame["date"].iloc[rows], frame["country_key"].iloc[rows], "week_country")
    boot = metrics.BlockBootstrap(keys, settings.replicates, settings.bootstrap_seed)

    out = []
    for scope, sel in pipeline.scopes(years).items():
        t = truth[sel]
        row = {"scope": scope, "fires": int(sel.sum()), "positives": int(t.sum())}
        for where, p in preds.items():
            part = {n: v[sel] for n, v in p.items()}
            for n in (*MODELS, "b3"):
                row[f"brier_{n}_{where}"] = metrics.brier(part[n], t)
            row[f"pr_auc_full_{where}"] = metrics.pr_auc(part["full"], t)
            row[f"gain_{where}"] = metrics.gain(part, t, "full", REFERENCES)
        row["gain_difference"] = row["gain_viirs"] - row["gain_centroid"]
        row["brier_full_difference"] = row["brier_full_viirs"] - row["brier_full_centroid"]
        if scope == "pooled":
            sample = {w: metrics.gain_replicates(boot, p, truth, "full", REFERENCES) for w, p in preds.items()}
            for w, s in sample.items():
                row[f"gain_{w}_low"], row[f"gain_{w}_high"] = metrics.interval(s)
            row["gain_difference_low"], row["gain_difference_high"] = metrics.interval(sample["viirs"] - sample["centroid"])
            diff = boot.means((preds["viirs"]["full"] - truth) ** 2 - (preds["centroid"]["full"] - truth) ** 2)[:, 0]
            row["brier_full_difference_low"], row["brier_full_difference_high"] = metrics.interval(diff)
        out.append(row)
    results = pd.DataFrame(out)
    results.to_csv(common.OUT / "s4_results.csv", index=False, lineterminator="\n", float_format="%.10g")

    positions = pd.read_csv(viirs.POSITIONS).set_index("fire_id").loc[small["fire_id"]]
    cells = viirs.positions().set_index("fire_id").loc[small["fire_id"]]
    new_cell = np.array([not (viirs.MAIN_RAW / cds.cell_path(a, b).name).exists()
                         for a, b in zip(cells["cell_lat"], cells["cell_lon"], strict=True)])
    sensitivity_columns = [c for c in features.model_columns("full", assembly.absences)]
    facts = pd.DataFrame([
        ("fires", len(small)), ("positives_y500", int(truth.sum())),
        ("mean_distance_km", float(positions["distance_km"].mean())),
        ("median_distance_km", float(positions["distance_km"].median())),
        ("max_distance_km", float(positions["distance_km"].max())),
        ("era5_cell_changed", int(positions["era5_cell_changed"].sum())),
        ("fwi_cell_changed", int(positions["fwi_cell_changed"].sum())),
        ("country_changed", int((frame[spec.COUNTRY].to_numpy()[position] != moved[spec.COUNTRY].to_numpy()[position]).sum())),
        ("model_columns_missing_centroid", int(frame.iloc[position][sensitivity_columns].isna().sum().sum())),
        ("model_columns_missing_viirs", int(moved.iloc[position][sensitivity_columns].isna().sum().sum())),
        ("b3_radius_km", b3[0]), ("b3_weight", b3[1]), ("new_cells_downloaded", len(list(viirs.EXTRA_RAW.glob("cell_*.zip")))),
        ("fires_with_new_cell", int(new_cell.sum())),
    ], columns=["fact", "value"])
    facts.to_csv(common.OUT / "s4_facts.csv", index=False, lineterminator="\n", float_format="%.10g")
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(results.round(5).T.to_string())
    print(facts.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("tune", "score"))
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    tune() if args.command == "tune" else score()


if __name__ == "__main__":
    main()
