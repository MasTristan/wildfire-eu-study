"""Q4, leaks: every column of the two fire tables, whether it may be a predictor at
day J, and what replaces it at the start point.

The script fails if a source column has no verdict, so a new column cannot slip
into the protocol unreviewed.

    uv run python notebooks/escalation/f04_leakage.py
"""

from __future__ import annotations

import common
import pandas as pd
import pyarrow.parquet as pq

FORBIDDEN, CONDITIONAL, TARGET, KEY = "interdit", "sous condition", "cible", "identifiant"
LANDCOVER = "occupation du sol autour du point de départ, millésime antérieur à l'année du feu (C3S/CCI 300 m ou CORINE)"

# column -> (status, reason, replacement, where the replacement comes from)
EFFIS = {
    "id": (KEY, "numéro attribué à la cartographie, porte l'ordre de traitement", "aucun", ""),
    "FIREDATE": (CONDITIONAL, "définit le jour J ; l'heure suit l'instant de cartographie ou de détection et change de format en 2020",
                 "date seule, jamais l'heure", "table EFFIS"),
    "FINALDATE": (FORBIDDEN, "durée du feu, connue après", "aucun", ""),
    "LASTUPDATE": (FORBIDDEN, "date de traitement, postérieure au feu", "aucun", ""),
    "COUNTRY": (CONDITIONAL, "connu au départ, mais attribué depuis le périmètre final",
                "pays du point de départ (Natural Earth)", "local : data/raw/reference"),
    "PROVINCE": (FORBIDDEN, "dérivée du périmètre, niveau fin qui mémorise les lieux", "aucun", ""),
    "COMMUNE": (FORBIDDEN, "dérivée du périmètre, quasi identifiant", "aucun", ""),
    "AREA_HA": (TARGET, "surface finale : cible et filtre de population", "aucun", ""),
    "BROADLEA": (FORBIDDEN, "part dans le périmètre final", LANDCOVER, "à télécharger"),
    "CONIFER": (FORBIDDEN, "part dans le périmètre final", LANDCOVER, "à télécharger"),
    "MIXED": (FORBIDDEN, "part dans le périmètre final", LANDCOVER, "à télécharger"),
    "SCLEROPH": (FORBIDDEN, "part dans le périmètre final", LANDCOVER, "à télécharger"),
    "TRANSIT": (FORBIDDEN, "part dans le périmètre final", LANDCOVER, "à télécharger"),
    "OTHERNATLC": (FORBIDDEN, "part dans le périmètre final", LANDCOVER, "à télécharger"),
    "AGRIAREAS": (FORBIDDEN, "part dans le périmètre final", LANDCOVER, "à télécharger"),
    "ARTIFSURF": (FORBIDDEN, "part dans le périmètre final", LANDCOVER, "à télécharger"),
    "OTHERLC": (FORBIDDEN, "part dans le périmètre final", LANDCOVER, "à télécharger"),
    "PERCNA2K": (FORBIDDEN, "part Natura 2000 du périmètre final",
                 "part Natura 2000 autour du point (UE seulement), ou abandon", "à télécharger (AEE)"),
    "CLASS": (FORBIDDEN, "état de consolidation du périmètre", "aucun", ""),
    "geometry": (FORBIDDEN, "forme finale ; son centroïde sert de position faute de mieux",
                 "premier hotspot VIIRS, ou agrégation sur un voisinage large", "à télécharger (archive FIRMS)"),
}

FACT = {
    "fire_event_key": (KEY, "contient l'id EFFIS", "aucun", ""),
    "source_key": (KEY, "constante dans la population EFFIS", "aucun", ""),
    "country_key": EFFIS["COUNTRY"],
    "commune_key": (FORBIDDEN, "vide pour EFFIS, quasi identifiant pour BDIFF", "aucun", ""),
    "firedate_key": EFFIS["FIREDATE"],
    "cause_key": (FORBIDDEN, "BDIFF seulement, établie après enquête", "aucun", ""),
    "landcover_dominant_key": (FORBIDDEN, "classe majoritaire du périmètre final", LANDCOVER, "à télécharger"),
    "area_ha": EFFIS["AREA_HA"],
    "ba_class": EFFIS["CLASS"],
    "pct_natura2000": EFFIS["PERCNA2K"],
    "centroid_lat": EFFIS["geometry"],
    "centroid_lon": EFFIS["geometry"],
}

# not columns of the tables, but features a design could derive from them
DERIVED = {
    "feux EFFIS récents au voisinage": (
        FORBIDDEN, "le périmètre voisin n'est pas publié le jour J ; leçon du spike Q1",
        "aucun ; au plus des hotspots VIIRS antérieurs à J, en analyse déclarée à part", "à télécharger"),
    "climatologie des grands feux du lieu": (
        CONDITIONAL, "utilise la cible : années d'apprentissage seulement, année de la ligne exclue",
        "référence B3, hors du modèle principal", "table EFFIS"),
    "nombre de feux le même jour": (
        FORBIDDEN, "connu seulement après cartographie de tous les feux du jour", "aucun", ""),
    "FWI et météo après J": (FORBIDDEN, "postérieurs au départ", "valeurs de J-1 et avant, jour J en variante déclarée", "FWI local, ERA5"),
}


def main() -> None:
    raw = list(common.load_perimeters().columns)
    derived_by_loader = {"country_key", "group", "fire_ts", "final_ts", "update_ts", "date", "year", "area_ha", "lon", "lat"}
    raw = [c for c in raw if c not in derived_by_loader]
    fact = pq.read_schema(common.EVENTS).names
    missing = sorted(set(raw) - set(EFFIS)) + sorted(set(fact) - set(FACT))
    if missing:
        raise SystemExit(f"columns without a leakage verdict: {missing}")
    rows = [("perimetres EFFIS", c, *EFFIS[c]) for c in raw]
    rows += [("fact_fireevent", c, *FACT[c]) for c in fact]
    rows += [("variable derivee", c, *v) for c, v in DERIVED.items()]
    out = pd.DataFrame(rows, columns=["table", "column", "status", "reason", "replacement", "source"])
    common.write(out, "f04_leakage.csv")
    common.write(out.groupby(["table", "status"]).size().rename("n").reset_index(), "f04_leakage_counts.csv")


if __name__ == "__main__":
    main()
