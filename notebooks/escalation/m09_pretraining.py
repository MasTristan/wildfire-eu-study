"""Checks recorded before the first training (section 2) and the data manifest (C8).

No model is fitted here and no variable is crossed with the target. The only
target figures are the counts of C4 for 2018-2023, which the protocol already
states; the burnt area of 2024-2025 is not read. 2024-2025 appear as counts of
fires, of country differences and of missing values, as section 12 allows.

    uv run python notebooks/escalation/m09_pretraining.py checks     # out/pretraining_checks.md
    uv run python notebooks/escalation/m09_pretraining.py manifest   # out/data_manifest.csv, before training
    uv run python notebooks/escalation/m09_pretraining.py verify     # C8
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Iterable
from datetime import date
from importlib.metadata import version
from pathlib import Path

import common
import m00_spec as spec
import m01_features as features
import numpy as np
import pandas as pd
from m00_spec import require

REPORT = common.OUT / "pretraining_checks.md"
MANIFEST = common.OUT / "data_manifest.csv"
TODO = "[TODO]"
PERIODS = {"2018-2021": common.TRAIN_YEARS, "2022-2023": common.VALID_YEARS, "2024-2025": common.HOLDOUT_YEARS}
EARLY, LATE = "2018-2023", "2024-2025"


# ---------------------------------------------------------------- manifest (C8)
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def roots() -> dict[str, Path]:
    return {"bronze": common.lake.BRONZE, "tables": features.tables_dir()}


def input_files(where: dict[str, Path]) -> list[str]:
    """Every file the assembly reads, as `root:relative/path`."""
    names = [f"bronze:effis_perimeters/{p.name}" for p in sorted((where["bronze"] / "effis_perimeters").glob("page_*.geojson"))]
    names += [f"bronze:cds_fwi/fwi_{a}.nc" for a in range(2017, 2027) if (where["bronze"] / f"cds_fwi/fwi_{a}.nc").exists()]
    names += [f"bronze:edo/{p.name}" for p in sorted((where["bronze"] / "edo").glob("sem03_m_edo_*.nc"))]
    names += ["bronze:reference/ne_countries.geojson", "tables:static.parquet", "tables:weather_daily.parquet"]
    return names


def locate(name: str, where: dict[str, Path]) -> Path:
    root, _, relative = name.partition(":")
    return where[root] / relative


def build_manifest(names: Iterable[str], where: dict[str, Path], facts: dict[str, object]) -> pd.DataFrame:
    rows = []
    for name in names:
        path = locate(name, where)
        require(path.exists(), f"C8: {name} is missing: the manifest covers the complete delivery")
        count: object = ""
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            count = pq.ParquetFile(path).metadata.num_rows
        rows.append({"item": name, "value": sha256(path), "rows": count})
    rows += [{"item": f"version:{k}", "value": version(k), "rows": ""} for k in spec.LIBRARY_VERSIONS]
    rows += [{"item": f"fact:{k}", "value": v, "rows": ""} for k, v in facts.items()]
    return pd.DataFrame(rows)


def verify_manifest(path: Path = MANIFEST, where: dict[str, Path] | None = None,
                    names: Iterable[str] | None = None) -> None:
    """C8: same files with the same fingerprints, and the library versions of the protocol."""
    require(path.exists(), f"C8: {path} is missing: write it before the first training")
    where = where or roots()
    table = pd.read_csv(path, dtype=str).set_index("item")["value"]
    for library, wanted in spec.LIBRARY_VERSIONS.items():
        require(version(library) == wanted, f"C8: {library} {version(library)}, the protocol cites {wanted}")
    recorded = [i for i in table.index if not i.startswith(("version:", "fact:"))]
    expected = list(names) if names is not None else input_files(where)
    require(set(recorded) == set(expected),
            f"C8: files differ from the manifest: {sorted(set(recorded) ^ set(expected))}")
    for name in recorded:
        file = locate(name, where)
        require(file.exists() and sha256(file) == table[name], f"C8: {name} changed since the manifest")


def prerequisites(files: Iterable[Path] = (), report: Path = REPORT, manifest: Path = MANIFEST) -> None:
    """What must exist before a model touches the real target."""
    require(report.exists() and TODO not in report.read_text(encoding="utf-8"),
            f"section 2: {report.name} is missing or incomplete")
    for path in files:
        require(path.exists(), f"section 9: {path} is missing")
    verify_manifest(manifest)


def write_manifest() -> None:
    require(not MANIFEST.exists(), f"{MANIFEST} exists: the data are frozen, changing them needs an amendment")
    perimeters = common.load_perimeters()
    population = features.population_frame(perimeters)
    features.check_counts(population)
    pages = sorted(common.PERIMETER_DIR.glob("page_*.geojson"))
    facts: dict[str, object] = {
        "perimeter snapshot, file date": date.fromtimestamp(max(p.stat().st_mtime for p in pages)).isoformat(),
        "perimeter snapshot, latest LASTUPDATE": perimeters["update_ts"].max().date().isoformat(),
        "population fires": len(population),
    }
    for period, years in PERIODS.items():
        rows = population[population["year"].isin(years)]
        facts[f"fires {period}"] = len(rows)
        if period != LATE:
            for target in spec.TARGET_HA:
                facts[f"positives {target} {period}"] = int(rows[target].sum())
    where = roots()
    build_manifest(input_files(where), where, facts).to_csv(MANIFEST, index=False, lineterminator="\n")
    print(f"written: {MANIFEST}")


# ---------------------------------------------------------------- report
def markdown(table: pd.DataFrame) -> list[str]:
    def cell(value: object) -> str:
        return f"{value:.4f}" if isinstance(value, float | np.floating) else str(value)

    lines = ["| " + " | ".join(str(c) for c in table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return lines


def share_table(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Missing counts and shares on the fit years and on the holdout, with the two rules of section 4."""
    early = frame[frame["year"].isin(spec.DEVELOPMENT_YEARS)]
    late = frame[frame["year"].isin(common.HOLDOUT_YEARS)]
    out = pd.DataFrame({
        "colonne": columns,
        f"manquants {EARLY}": [int(early[c].isna().sum()) for c in columns],
        f"part {EARLY}": [float(early[c].isna().mean()) for c in columns],
        f"manquants {LATE}": [int(late[c].isna().sum()) for c in columns],
        f"part {LATE}": [float(late[c].isna().mean()) for c in columns],
    })
    out["plus de 20 %"] = np.where(out[f"part {EARLY}"] > spec.MISSING_LIMIT, "oui", "non")
    gap = out[f"part {LATE}"] - out[f"part {EARLY}"]
    out["écart > 5 points"] = np.where(gap > spec.HOLDOUT_GAP_LIMIT, "oui", "non")
    return out


def by_period(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    out = pd.DataFrame({p: frame[frame["year"].isin(y)].groupby(key).size() for p, y in PERIODS.items()})
    return out.fillna(0).astype(int).rename_axis(key).reset_index()


def date_section() -> list[str]:
    table = pd.read_csv(common.OUT / "f03_viirs_date_offset.csv", dtype={"first_detection_offset_days": str})
    return [
        "## 1. Date de J", "",
        "Reprise de `out/f03_viirs_date_offset.csv` (FEASIBILITY.md) : Espagne, Portugal et Grèce, 2019-2023, "
        "jour de la première détection VIIRS S-NPP (UTC) moins la date de `FIREDATE`, dans une fenêtre de "
        "5 jours. `none_in_window` : aucune détection dans la fenêtre.", "",
        *markdown(table), "",
        "Fuseau supposé : EFFIS ne documente pas celui de `FIREDATE` ; la date est prise telle quelle et "
        "comparée à la date d'acquisition VIIRS en UTC. Limite : 2018 n'est pas couvert par ces sorties.", "",
    ]


def population_section(population: pd.DataFrame) -> list[str]:
    rows = []
    for period, years in PERIODS.items():
        part = population[population["year"].isin(years)]
        row = {"période": period, "feux": len(part)}
        for target in spec.TARGET_HA:
            label = f"positifs {spec.TARGET_HA[target]} ha"
            row[label] = "non lus" if period == LATE else str(int(part[target].sum()))
        rows.append(row)
    published = pd.read_csv(common.OUT / "f02_rates_by_period_group.csv")
    published = published[published["period"].isin(["train_2018_2021", "valid_2022_2023"])
                          & published["group"].isin(common.EUROPE_GROUPS)]
    published = published[["period", "group", "n", "pos_ge500", "rate_ge500", "pos_ge1000", "rate_ge1000"]]
    countries = by_period(population, "country_key")
    return [
        "## 2. Population et découpage (C4)", "",
        f"{len(population)} feux ; `fire_id` unique ; effectifs de toutes les périodes et positifs de 2018-2023 "
        "égaux au tableau de la section 2 du protocole (le programme échoue sinon). La cible de 2024-2025 "
        "n'est pas lue : ses positifs sont vérifiés pendant le passage.", "",
        *markdown(pd.DataFrame(rows)), "",
        "### Feux par pays (code EFFIS), comptages sans cible", "",
        *markdown(countries), "",
        "### Équilibre des classes par groupe de pays, 2018-2023", "",
        "Aucun croisement nouveau : lignes reprises de `out/f02_rates_by_period_group.csv`, publié par la "
        "faisabilité avant le protocole. Le détail par pays n'est pas calculé avant le premier entraînement "
        "(aucun contrôle consigné ne touche la cible).", "",
        *markdown(published), "",
    ]


def country_section(frame: pd.DataFrame) -> list[str]:
    ne = np.asarray(spec.COUNTRY_CODES)[frame[spec.COUNTRY].to_numpy()]
    differs = frame.assign(pays=ne)[ne != frame["country_key"].to_numpy()]
    totals = [{"période": p, "feux": int(frame["year"].isin(y).sum()),
               "pays différent du code EFFIS": int(differs["year"].isin(y).sum())} for p, y in PERIODS.items()]
    pairs = by_period(differs.assign(paire=differs["country_key"] + " -> " + differs["pays"]), "paire")
    return [
        "## 3. Pays Natural Earth contre code EFFIS", "",
        *markdown(pd.DataFrame(totals)), "",
        "Paires (code EFFIS -> pays Natural Earth au centroïde, sinon polygone le plus proche) :", "",
        *(markdown(pairs) if len(pairs) else ["Aucune."]), "",
    ]


def land_cover_section(frame: pd.DataFrame) -> list[str]:
    absent = frame[spec.LAND_COVER[0]].isna()
    rows = []
    for period, years in {EARLY: spec.DEVELOPMENT_YEARS, LATE: common.HOLDOUT_YEARS}.items():
        sel = frame["year"].isin(years)
        turkey = sel & (frame["country_key"] == "TR")
        rows.append({
            "période": period, "feux": int(sel.sum()), "sans occupation du sol": int((sel & absent).sum()),
            "part": float((sel & absent).sum() / sel.sum()), "feux TR": int(turkey.sum()),
            "TR sans occupation du sol": int((turkey & absent).sum()),
            "autres pays": ", ".join(f"{c} {n}" for c, n in
                                     frame[sel & absent & ~turkey].groupby("country_key").size().items()) or "aucun",
        })
    gap = rows[1]["part"] - rows[0]["part"]
    return [
        "## 5. Occupation du sol en Turquie", "",
        *markdown(pd.DataFrame(rows)), "",
        f"Écart entre {LATE} et {EARLY} : {100 * gap:.1f} points, au-delà de la tolérance de 5 points. La règle de "
        "la section 4 du protocole s'applique (passage avec les manquants, verdict qui le dit, sensibilité S6), "
        "sauf rasters CORINE officiels couvrant la Turquie avant le premier entraînement (amendement 3).", "",
    ]


def fwi_columns_raw_and_filled(population: pd.DataFrame, wide_fwi: pd.DataFrame) -> list[str]:
    raw = population[["fire_id", "year"]].join(wide_fwi, on="fire_id")
    filled_wide, report = features.substitute_fwi(wide_fwi, population, features.fwi_day_reader())
    filled = population[["fire_id", "year"]].join(filled_wide, on="fire_id")
    columns = list(wide_fwi.columns)
    return [
        "### FWI au point de grille le plus proche, avant substitution", "", *markdown(share_table(raw, columns)), "",
        "### FWI après substitution (point valide le plus proche à la même date)", "",
        *markdown(share_table(filled, columns)), "",
        f"Valeurs demandées : {int(report['asked'])} ; remplies : {int(report['filled'])} ; distance la plus "
        f"grande entre le centroïde et le point retenu : {report['max_distance_km']:.1f} km.", "",
    ]


def build_report() -> list[str]:
    population = features.load_population()
    features.check_counts(population)
    folder = features.tables_dir()
    static = pd.read_parquet(folder / "static.parquet")
    fixed = features.static_features(static, population)  # C3 and C4
    frame = population.drop(columns=list(spec.TARGET_HA)).copy()
    frame[spec.MONTH] = frame["date"].dt.month
    polygons = features.natural_earth_polygons()
    frame[spec.COUNTRY] = features.country_codes(features.assign_countries(frame["lon"], frame["lat"], polygons))
    frame = frame.join(fixed, on="fire_id")
    spei_at = features.spei3_files_reader()
    starts = features.closed_dekad_start(pd.DatetimeIndex(frame["date"]))
    frame[spec.SPEI] = spei_at(starts, frame["lon"].to_numpy(), frame["lat"].to_numpy())
    extra = static.set_index("fire_id").reindex(frame["fire_id"])
    frame["lc_other"] = extra["lc_other"].to_numpy()
    weather_path = folder / "weather_daily.parquet"

    lines = [
        "# Contrôles consignés avant le premier entraînement", "",
        "Produit par `m09_pretraining.py checks`. Aucun modèle ajusté, aucune variable croisée avec la cible ; "
        "2024-2025 n'apparaissent qu'en comptages (feux, pays, manquants).", "",
        *date_section(),
        *population_section(population),
        *country_section(frame),
        "## 4. Manquants par colonne (section 4)", "",
        "### Variables statiques, mois, pays", "",
        "`lc_other` est la colonne de bouclage : citée ici, jamais dans un modèle.", "",
        *markdown(share_table(frame, [*spec.STATIC, "lc_other", spec.MONTH, spec.COUNTRY])), "",
        "### SPEI-3 (dernière décade close strictement avant J)", "",
        *markdown(share_table(frame, [spec.SPEI])), "",
        *fwi_columns_raw_and_filled(population, features.direct_fwi(population)),
        *land_cover_section(frame),
        "## 6. Contrôles automatiques sur les données disponibles", "",
        "- C3 : millésime d'occupation du sol strictement avant l'année du feu et époque de population non "
        "postérieure : vérifiés sur la table statique.",
        "- C4 : bijection de `fire_id` entre la table statique et les 21 909 feux : vérifiée.", "",
    ]
    if not weather_path.exists():
        lines += [
            f"## 7. Météo {TODO}", "",
            "`weather_daily.parquet` n'est pas livré : les contrôles suivants restent à faire, et aucun modèle "
            "ne doit toucher la cible réelle avant. Relancer cette commande après la livraison les remplit.", "",
            "- manquants par colonne météo, FWI et SPEI-3 livrés, J-7 à J+2, 2018-2023 et 2024-2025 ;",
            "- colonnes obligatoires présentes, colonnes absentes ou manquantes sur plus de 20 %, variante PP ;",
            "- C2 (date = J + décalage) et C3 (SPEI-3 livré égal à la décade close avant J) ;",
            "- C4 : bijection de `fire_id` de la table météo ;",
            "- puis `m09_pretraining.py manifest` (empreintes SHA-256, C8).", "",
        ]
        return lines
    weather = pd.read_parquet(weather_path)
    daily = features.pivot_weather(weather, population)  # C2 and C4
    features.check_spei(daily[spec.SPEI], population, spei_at)
    filled, report = features.substitute_fwi(daily, population, features.fwi_day_reader())
    full = population[["fire_id", "year"]].join(filled, on="fire_id")
    full[spec.MONTH], full[spec.COUNTRY] = frame[spec.MONTH].to_numpy(), frame[spec.COUNTRY].to_numpy()
    full = full.join(fixed, on="fire_id")
    absences, pp = features.declare_absences(full)
    lines += [
        "## 7. Météo, FWI et SPEI-3 livrés", "",
        "C2 (date = J + décalage), C3 (SPEI-3) et C4 (bijection) vérifiés. FWI après substitution : "
        f"{int(report['filled'])} valeurs remplies sur {int(report['asked'])} manquantes.", "",
        *markdown(share_table(full, list(daily.columns))), "",
        "Colonnes absentes : " + ("; ".join(f"`{c}` ({why})" for c, why in absences.items()) or "aucune") + ".", "",
        "Variante PP : " + ("possible." if pp else "non faite, colonnes de J+1 ou J+2 absentes."), "",
        "Colonnes par modèle (C1) : " + ", ".join(
            f"{n} {len(features.model_columns(n, absences))}" for n in spec.FEATURE_SETS) + ".", "",
    ]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("checks", "manifest", "verify"))
    command = parser.parse_args().command
    if command == "checks":
        require(not MANIFEST.exists(), "the data manifest exists: the recorded checks are frozen with it")
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text("\n".join(build_report()), encoding="utf-8", newline="\n")
        print(f"written: {REPORT}")
    elif command == "manifest":
        require(REPORT.exists() and TODO not in REPORT.read_text(encoding="utf-8"),
                "record the complete checks before the manifest")
        write_manifest()
    else:
        verify_manifest()
        print("C8: the files match the manifest")


if __name__ == "__main__":
    main()
