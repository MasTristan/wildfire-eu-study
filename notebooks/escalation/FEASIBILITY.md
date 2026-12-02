# Faisabilité : la question « escalade »

Question à instruire : au départ d'un feu, avec seulement ce qu'on sait le jour J, peut-on dire
s'il deviendra grand, mieux que l'indice FWI seul ?

Ce document prépare le protocole pré-enregistré. Aucun modèle n'a été entraîné, aucun lien entre
variable explicative et cible n'a été mesuré. Mesures faites le 2026-11-30.

## Règle suivie et exposition des données

Seuls des comptages, des taux de base, des taux de couverture, des contrôles de qualité et des
coûts sont calculés. Les croisements avec la surface finale se limitent à ceux que l'étude de
sélection et de cible demande : plancher de cartographie par année, pays et `CLASS` (question 1),
taux de base par année et groupe de pays (question 2), nombre de pays et de blocs semaine x pays
contenant des positifs (question 7).

Non calculé, parce que cela croiserait une variable avec la surface ou la cible : l'évolution avec
la taille de l'erreur de date, de l'erreur de position ou de l'écart de FWI ; la part de positifs
selon le mois, les feux voisins ou la météo ; l'effet de `CLASS` sur la surface au-delà du plancher
de 2026. Ces points restent sans réponse chiffrée.

Exposition des années 2024-2025, à consigner dans le protocole :

- dans les scripts, elles n'apparaissent qu'en comptages (effectifs, classes de taille, positifs,
  couverture) ;
- une exploration préalable, hors scripts, a affiché les quantiles bas et la médiane de surface par
  année, 2024-2025 comprises, sans aucune variable explicative ;
- la carte de modèle Q2 (queue des tailles) utilise déjà des surfaces jusqu'en 2025, et le spike Q1
  a testé sur 2022-2023. Le holdout est gelé pour cette question, pas vierge pour le dépôt.

## Reproduire

Depuis la racine du dépôt, après `uv sync`. Les entrées sont lues seulement.

```powershell
$env:WILDFIRE_BRONZE = "<dossier des données>\data\raw"
```

```powershell
$env:WILDFIRE_GOLD_STAR = "<dossier des données>\data\lake\gold\star"
```

```powershell
$env:WILDFIRE_SPIKE_RAW = "<dossier des données>\data\raw\spike_q1"
```

| Question | Commande | Sorties dans `out/` | Réseau |
|---|---|---|---|
| 1 | `uv run python notebooks/escalation/f01_inventory.py` | `f01_*` | non |
| 2 | `uv run python notebooks/escalation/f02_target.py` | `f02_*` | non |
| 3 | `uv run python notebooks/escalation/f03_start.py` (après f01) | `f03_*` | non |
| 4 | `uv run python notebooks/escalation/f04_leakage.py` | `f04_*` | non |
| 5 | `uv run python notebooks/escalation/f05_weather.py` | `f05_*` | non |
| 5 | `uv run python notebooks/escalation/f06_arco_cost.py` (après f05) | `f06_*` | environ 106 Mo |
| 5 | `uv run python notebooks/escalation/f07_cds_timeseries.py` (après f05, clé CDS) | `f07_*` | environ 6 Mo |
| 6 | `uv run python notebooks/escalation/f08_static.py` (après f06) | `f08_*` | en-têtes seuls |
| 7 et 8 | `uv run python notebooks/escalation/f09_split_risks.py` | `f09_*` | non |

## 1. Sélection : ce que EFFIS cartographie

Contrôle (`f01_reconcile.csv`) : 102 440 objets dans les pages brutes, 102 417 identifiants
uniques, 102 414 avec un pays reconnu, soit exactement les lignes EFFIS de `fact_fireevent` (mêmes
dates, surfaces et centroïdes). `AREA_HA` est entier ; 975 feux valent 0 (surface sans doute inférieure à 1 ha).

Plancher par année, tous pays (`f01_floor_by_year.csv`, hectares) :

| Année | Feux | Minimum | p1 | p5 | p10 |
|---|---|---|---|---|---|
| 2016 | 1 331 | 15 | 26 | 37 | 47 |
| 2017 | 3 114 | 15 | 29 | 35 | 40 |
| 2018 | 1 212 | 20 | 24 | 27 | 29 |
| 2019 | 3 864 | 21 | 21 | 22 | 25 |
| 2020 | 6 773 | 1 | 2 | 4 | 7 |
| 2021 | 7 317 | 0 | 1 | 2 | 4 |
| 2022 | 13 157 | 0 | 1 | 2 | 3 |
| 2023 | 9 372 | 0 | 1 | 2 | 3 |
| 2026 (partiel) | 12 950 | 0 | 0 | 1 | 1 |

En 2024 et 2025 (comptages), 11 231 feux sur 20 150 et 15 079 sur 23 177 sont sous 30 ha : le
plancher bas se maintient. La page EFFIS sur la cartographie rapide décrit des périmètres MODIS
d'environ 30 ha ou plus au départ, puis l'apport de Sentinel-2 à partir de 2018 pour des feux plus
petits ([EFFIS](https://forest-fire.emergency.copernicus.eu/about-effis/technical-background/rapid-damage-assessment)).
Dans les données, la bascule visible est en 2020.

Par pays (`f01_floor_by_country_year.csv`) : pour ES, PT, FR, IT, GR et TR, le 5e centile va de 21 à
64 ha sur 2016-2019 et de 1 à 2 ha sur 2022-2023. La bascule est plus lente ailleurs (5e centile
encore à 22 à 25 ha en 2020 pour RO, RS et BA).

Un filtre à 30 ha ne suffit pas à rendre les premières années comparables. Rapport entre le nombre
de feux de 30 à 50 ha (ou 50 à 100 ha) et le nombre de feux de 100 à 500 ha, population candidate
(`f01_population_size_bins.csv`) :

| Année | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|
| 30-50 / 100-500 | 0,19 | 0,46 | 1,48 | 0,84 | 0,85 | 0,94 | 0,98 | 1,12 | 1,03 | 0,92 |
| 50-100 / 100-500 | 0,48 | 0,76 | 0,95 | 0,96 | 0,92 | 0,86 | 0,95 | 1,05 | 0,96 | 0,89 |

2016 et 2017 manquent manifestement des feux sous 100 ha. À partir de 2018 les rapports sont du même
ordre (2018 un peu haut sur 30-50 ha).

Effet de `CLASS` (`f01_class_counts.csv`, `f01_floor_by_class_2026.csv`) : de 2016 à 2025, tous les
feux sont `FireSeason`. Seule 2026 mêle les états : 10 558 `FireSeason`, 2 164 `30DAYS`, 220 `7DAYS`,
8 `1DAY`. Le plancher est le même (minimum 0, p5 1 ha) sauf pour les 8 `1DAY` (minimum 7 ha, trop peu
pour conclure). `CLASS` ne filtre rien avant 2026.

**Population proposée** : périmètres EFFIS de 30 ha ou plus, Europe et Turquie, 2018-2025, soit
21 909 feux. Exclus : Ukraine et Russie (12 427 feux de 30 ha ou plus sur 2020-2025, contexte de
guerre, à traiter à part), Afrique du Nord et Levant (2 855 feux sur 2018-2025, hors périmètre
européen et hors CORINE). Détail annuel : `f01_population_funnel.csv`. Les effectifs par pays
varient d'un facteur 10 d'une année à l'autre (TR : 62 feux en 2022, 663 en 2024 ; RO : 719 en 2022,
60 en 2023) sans qu'on sache séparer l'activité réelle de l'effort de cartographie.

La question a un sens **conditionnel** : « parmi les feux qui atteindront 30 ha, lesquels dépasseront
le seuil ? ». Au jour J, on ne sait pas si un feu atteindra 30 ha ; cette sélection utilise la surface
finale et le protocole doit le dire dans l'énoncé du résultat.

## 2. Cible : taux de base

Population candidate (`f02_rates_by_year.csv`). q90 est le 90e centile de la surface finale sur
2018-2021, soit 386 ha (q95 : 689 ha, `f02_thresholds.csv`), appliqué tel quel aux autres années.

| Année | Feux | ≥ 100 ha | ≥ 500 ha | ≥ 1 000 ha | ≥ q90 |
|---|---|---|---|---|---|
| 2016 | 1 170 | 791 (67,6 %) | 228 (19,5 %) | 111 (9,5 %) | 298 (25,5 %) |
| 2017 | 2 703 | 1 435 (53,1 %) | 396 (14,7 %) | 199 (7,4 %) | 488 (18,1 %) |
| 2018 | 1 018 | 339 (33,3 %) | 60 (5,9 %) | 28 (2,8 %) | 90 (8,8 %) |
| 2019 | 2 680 | 1 075 (40,1 %) | 186 (6,9 %) | 64 (2,4 %) | 241 (9,0 %) |
| 2020 | 3 096 | 1 258 (40,6 %) | 216 (7,0 %) | 99 (3,2 %) | 314 (10,1 %) |
| 2021 | 2 646 | 1 084 (41,0 %) | 219 (8,3 %) | 110 (4,2 %) | 299 (11,3 %) |
| 2022 | 3 697 | 1 442 (39,0 %) | 270 (7,3 %) | 134 (3,6 %) | 370 (10,0 %) |
| 2023 | 1 959 | 715 (36,5 %) | 141 (7,2 %) | 68 (3,5 %) | 184 (9,4 %) |
| 2024 | 3 167 | 1 218 (38,5 %) | 237 (7,5 %) | 111 (3,5 %) | 324 (10,2 %) |
| 2025 | 3 646 | 1 526 (41,9 %) | 357 (9,8 %) | 199 (5,5 %) | 445 (12,2 %) |

Seuil 500 ha par grand groupe de pays, positifs / feux (`f02_rates_by_period_group.csv`, détail
annuel dans `f02_rates_by_group_year.csv`) :

| Groupe | 2018-2021 | 2022-2023 | 2024-2025 |
|---|---|---|---|
| Ibérie (ES, PT) | 104 / 1 584 (6,6 %) | 122 / 1 290 (9,5 %) | 161 / 951 (16,9 %) |
| France, Italie, Malte | 93 / 2 290 (4,1 %) | 70 / 1 524 (4,6 %) | 36 / 1 407 (2,6 %) |
| Balkans, Grèce, Roumanie, Moldavie | 327 / 3 493 (9,4 %) | 180 / 2 144 (8,4 %) | 287 / 2 964 (9,7 %) |
| Turquie, Chypre, Géorgie | 107 / 1 387 (7,7 %) | 22 / 258 (8,5 %) | 93 / 1 122 (8,3 %) |
| Centre et Nord | 50 / 686 (7,3 %) | 17 / 440 (3,9 %) | 17 / 369 (4,6 %) |
| **Total** | **681 / 9 440 (7,2 %)** | **411 / 5 656 (7,3 %)** | **594 / 6 813 (8,7 %)** |
| Hors population : Ukraine, Russie | 78 / 307 (25,4 %) | 172 / 2 654 (6,5 %) | 496 / 9 466 (5,2 %) |
| Hors population : Afrique du Nord, Levant | 237 / 1 619 (14,6 %) | 67 / 498 (13,5 %) | 34 / 738 (4,6 %) |

- **100 ha** : environ 40 % de positifs ; équilibré, mais « 100 ha » n'est guère un grand feu.
- **500 ha** : 6 à 10 % par an depuis 2018, 594 positifs sur 2024-2025. Candidat principal.
- **1 000 ha** : 2 à 5,5 %, 310 positifs sur 2024-2025 ; des groupes tombent à 0 ou 1 positif certaines
  années. Utilisable en sensibilité.
- Un quantile (q90) donne presque la même chose que 500 ha avec un seuil moins lisible.

Oui, il y a assez de positifs pour un holdout de deux ans au total, pas pour des conclusions par
groupe et par an (Centre et Nord : 1 positif en 2024 ; France et Italie : 7).

## 3. Date et position de départ

### Date

- Heure (`f03_firedate_time_presence.csv`) : absente de 2016 à 2019 (2 feux sur 9 521), présente pour
  65 % à 90 % des feux depuis 2020. 66 % des heures de 2020-2023 sont avant 12 h ; elles se groupent
  entre 9 h et 13 h (72 %) et entre 21 h et 2 h (21 %). Le fuseau n'est pas documenté. Ce profil
  ressemble à des heures de passage satellite plutôt qu'à des heures de mise à feu (hypothèse, non
  vérifiée). La page EFFIS citée plus haut prévient que les dates publiées peuvent ne pas être celles
  de l'allumage et de l'extinction.
- `LASTUPDATE` (`f03_dates_counts.csv`, `f03_lastupdate_lag.csv`) : tous les feux 2016-2021 ont été
  mis à jour une année ultérieure (retraitement en bloc ; médiane 1 995 jours pour 2016, 198 pour
  2021). Médiane de 9 jours en 2022 et de 6 en 2023. C'est la **dernière** mise à jour : le délai de
  première publication reste inconnu. Valeurs antérieures à `FIREDATE` : 1 en 2022, 44 en 2025,
  17 en 2026.
- `FINALDATE` n'est jamais antérieure à `FIREDATE`. En 2023, 82 % des feux commencent et finissent le
  même jour, 17 % durent 1 à 2 jours de plus, 1,7 % trois jours ou plus (2025 : 74 %, 25 %, 1,0 %).
- Doublons et fusions (`f03_duplicates.csv`, `f03_multipart_counts.csv`) : 23 doublons de pagination
  retirés ; aucune géométrie identique sous deux identifiants ; 2 quasi-doublons. Sur les 25 782 feux
  de la population 2016-2025, 585 (2,3 %) ont un périmètre qui en touche un autre à 3 jours près,
  3 813 (15 %) ont un autre centroïde à 5 km le même jour, 63 (0,2 %) sont en plusieurs polygones. Un
  feu fusionné en un seul polygone ne peut pas être détecté ici.

Confrontation aux détections VIIRS S-NPP, Espagne, Portugal et Grèce, 2019-2023, détections à moins
de 500 m du périmètre et à 5 jours près (`f03_viirs_date_offset.csv`), 3 051 feux :

| Première détection par rapport à `FIREDATE` | Part |
|---|---|
| Avant (J-5 à J-1) | 3,4 % |
| Le même jour | 59,2 % |
| Le lendemain | 10,5 % |
| J+2 à J+5 | 1,3 % |
| Aucune dans la fenêtre | 25,6 % |

Le spike Q1, par un appariement plus large (mailles 3 x 3), trouvait 75 % le même jour et 6,5 % sans
détection (`../spike_q1/out/concordance_offsets.csv`). Dans les deux cas, quand VIIRS voit le feu,
`FIREDATE` coïncide le plus souvent avec la première détection, avec surtout un écart d'un jour
sinon.

### Position

On ne dispose que du centroïde du périmètre final. Taille des périmètres, 18 969 feux 2016-2023
(`f03_perimeter_extent_km.csv`, km) :

| Mesure | Médiane | p90 | p99 | Maximum |
|---|---|---|---|---|
| Rayon équivalent | 0,51 | 1,20 | 3,20 | 17,5 |
| Distance du centroïde au sommet le plus éloigné | 0,89 | 2,22 | 6,29 | 36,5 |

Face aux mailles (`f03_perimeter_grid_shares.csv`) : 7,8 % des périmètres touchent au moins deux
mailles de 0,5° et 14,7 % au moins deux mailles de 0,25° ; 1,7 % ont un sommet à plus de 5 km du
centroïde ; 5,4 % des centroïdes sont hors de leur périmètre. En prenant pour chaque feu la maille la
plus différente parmi celles que touche le périmètre, le FWI du jour J s'écarte de plus de 5 points de
celui du centroïde pour 3,0 % des feux, et change de classe de danger pour 3,0 %
(`f03_fwi_perimeter_mismatch.csv`).

Centroïde contre position des premières détections VIIRS du premier jour, 2 271 feux détectés
(`f03_viirs_start_to_centroid_km.csv`, `f03_viirs_position_shares.csv`) : écart médian 0,36 km, p90
1,13 km, p99 4,63 km ; 0,9 % à plus de 5 km ; maille de 0,25° différente pour 3,0 %, de 0,5° pour
1,7 % ; écart de FWI de plus de 5 points pour 0,6 %.

**Conclusion** : le centroïde ne fausse pas sensiblement l'appariement météo à 0,25° ou 0,5°. Il peut
en revanche faire fuiter la forme finale dans toute variable fine (occupation du sol, distance aux
routes à moins de 1 km) : le centroïde d'un feu qui s'est étendu est déplacé là où le feu est allé.
Parade : agréger ces variables sur un disque d'au moins 5 km, et refaire le résultat en sensibilité
avec la position VIIRS sur le sous-ensemble où elle existe. Le premier hotspot est lui-même une
position détectée, pas le point d'allumage.

## 4. Fuites : variables interdites et remplacements

La liste complète, colonne par colonne des deux tables, est produite par `f04_leakage.py`
(`out/f04_leakage.csv`) ; le script échoue si une colonne n'a pas de verdict.

| Variable | Verdict | Remplacement au point de départ | Source |
|---|---|---|---|
| `AREA_HA`, `area_ha` | cible et filtre | aucun | |
| `FINALDATE`, `LASTUPDATE` | interdites | aucun | |
| `CLASS`, `ba_class` | interdites | aucun | |
| Parts `BROADLEA` à `OTHERLC`, `landcover_dominant_key` | interdites | occupation du sol autour du point, millésime antérieur à l'année du feu | à télécharger |
| `PERCNA2K`, `pct_natura2000` | interdites | part Natura 2000 autour du point (UE seule) ou abandon | à télécharger |
| `geometry`, `centroid_lat`, `centroid_lon` | interdites comme variables ; centroïde utilisé comme position faute de mieux | disque de 5 km, sensibilité VIIRS | archive FIRMS |
| `COUNTRY`, `country_key` | sous condition | pays du point (Natural Earth) | local |
| `FIREDATE`, `firedate_key` | sous condition : la date seule, jamais l'heure | | |
| `PROVINCE`, `COMMUNE`, `commune_key`, `id`, `fire_event_key` | interdites (quasi-identifiants) | aucun | |
| `cause_key` | interdite (établie après coup, BDIFF seul) | aucun | |
| Feux EFFIS récents au voisinage, nombre de feux du jour | interdites (périmètres non publiés au jour J, leçon du spike Q1) | aucun | |
| Climatologie des grands feux du lieu | sous condition (référence B3 seulement, années d'apprentissage, hors année de la ligne) | | table EFFIS |
| Météo et FWI après J | interdits | J-1 et avant ; jour J, voir ci-dessous | local, ERA5 |

Sur le jour J : la réanalyse n'est pas disponible le jour même (latence d'environ 5 jours pour ERA5),
et le FWI du jour J repose sur la météo de la mi-journée, souvent postérieure à l'heure de
`FIREDATE`. Utiliser le jour J revient à supposer une prévision parfaite. Le faire pour le modèle
**et** pour les références, et prévoir la variante J-1 seul.

## 5. Météo au jour J

### FWI

`f05_fwi_coverage_by_year.csv`, point de grille 0,5° le plus proche du centroïde, 25 782 feux
2016-2025 : 84 valeurs manquantes (0,33 %, points masqués par le produit, sans doute côtiers), toutes récupérables par un point voisin ;
aucun feu hors grille ; les 7 jours précédents sont couverts. En 2026, les fichiers s'arrêtent au
30 avril : 747 feux sur 1 885 n'ont pas de FWI. Seul le FWI total à 0,5° est local pour toute
l'Europe ; les sept composantes à 0,25° n'existent localement que pour l'Ibérie et la Grèce 2019-2023
(un téléchargement EWDS est codé dans `src/`, non chiffré ici).

SPEI-3 (`f05_spei_coverage.csv`, local, 2016-2026) : à la maille la plus proche, pour la dernière
décade terminée avant J (règle de `src/features/daily.spei_daily`), 76 valeurs manquantes sur 25 782
(0,29 %). EDO peut recalculer ses valeurs après coup.

ERA5 journalier local : 4 768 feux sur 25 782 couverts (18,5 %, `f05_local_daily_era5.csv`). L'ERA5
mensuel à 0,5° (1991-2026) ne donne rien au jour J.

### Besoins d'extraction

`f05_extraction_needs.csv`, population 2018-2025 (21 909 feux) : 2 338 jours distincts pour J seul,
2 858 pour J à J-7, 2 950 pour J à J-30 ; 3 302 mailles de 0,25° distinctes.

### Voie A : ARCO-ERA5 (mesurée)

Le stockage est découpé en un bloc par heure et par variable pour le globe entier : le coût dépend des
heures lues, pas du nombre de feux. Échantillon : les 718 feux de la population d'août 2021, J à J-7,
soit 38 jours.

| Mesure | Valeur | Fichier |
|---|---|---|
| Volume exact des 4 560 blocs (5 variables), par en-têtes | 12,1 Go | `f06_arco_sample_month_volume.csv` |
| Extraction chronométrée : 40 blocs, 8 fils, 48 feux | 105,6 Mo en 4,0 à 5,2 s, soit 20 à 27 Mo/s (deux passages, le CSV garde le dernier) | `f06_arco_timed_sample.csv` |
| Valeurs extraites, non finies | 1 920, 0 | idem |
| Mois d'été extrapolé | 8 à 10 min | `f06_arco_extrapolation.csv` |

Le mois entier n'a **pas** été téléchargé (12 Go, au-delà du plafond de 500 Mo). Recoupement : le
spike Q1 a mesuré 286 à 462 s par mois complet avec 8 fils (`../spike_q1/VERDICT.md`, section 9).

Extrapolation, 2018-2025 (linéaire en nombre de blocs) :

| Fenêtre | Heures par jour | Volume transféré | Durée |
|---|---|---|---|
| J | 24 | 742 Go | 8 à 10 h |
| J à J-7 | 24 | 907 Go | 9 à 12 h |
| J à J-30 | 24 | 936 Go | 10 à 13 h |
| J à J-7 | 4 | 151 Go | 1,6 à 2,1 h |

Réduire à 4 heures par jour change la définition des agrégats (maximum, minimum, cumul de pluie) : à
éviter pour la pluie.

Variables (`f06_arco_store.csv`, `f06_arco_single_level_variables.csv`) : 262 champs de surface ou de
niveau unique, données jusqu'au 2026-07-31, dont température et point de rosée à 2 m, vent à 10 m et
100 m, précipitations, rafales, hauteur de couche limite, humidité du sol (4 niveaux), indice foliaire.
Poids d'un bloc horaire : 1,2 à 3,3 Mo selon le champ (`f06_arco_mb_per_hour.csv`).

### Voie B : séries ponctuelles du CDS (mesurée sur 6 requêtes)

Jeu [`reanalysis-era5-single-levels-timeseries`](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries)
(CC-BY 4.0) : une requête rend toute la période pour une maille. 6 variables (température, point de
rosée, vent u et v, précipitations, rafales), 2017-12-01 à 2025-12-31 :

| Mesure | Valeur |
|---|---|
| Taille d'une réponse | 2,0 Mo (`f07_cds_timeseries_sample.csv`) |
| Durée d'une requête neuve | 23 à 36 s (6 requêtes sur deux passages) |
| La même requête, déjà servie | 1 à 3 s : cache du service, à ne pas utiliser pour extrapoler |
| 3 302 mailles | 6,7 Go, 22 à 32 h en séquentiel (`f07_cds_timeseries_extrapolation.csv`, dernier passage : 32 h) |

Les trois mailles du script sont tirées au hasard à chaque passage pour éviter de chronométrer le
cache.

Volume environ 135 fois plus faible que la voie A. Non mesuré : la tenue de la file CDS sur des
milliers de requêtes (le spike Q1 a vu la file s'arrêter sur des requêtes maillées) et le parallélisme
autorisé. Ce jeu ne propose pas l'humidité du sol, et c'est une version regrillée : comparer un
échantillon à ARCO avant de s'en servir.

Open-Meteo n'a pas été mesuré : quota gratuit non commercial, atteint dès le spike Q1.

## 6. Variables statiques au point de départ

Existant (`f08_local_inventory.csv`) : champs statiques ERA5 à 0,25° (couverture et type de
végétation, masque terre-mer, géopotentiel) pour l'Ibérie (24 % de la population 2016-2025) et la
Grèce (10 %) seulement ; polygones pays Natural Earth. Aucun fichier d'occupation du sol fine, de
relief fin, de population ni de routes. `s03_download_landcover.py` ne télécharge que ces champs
ERA5 ; un asset équivalent pour l'Europe est codé dans `src/orchestration/assets/features.py`.

À télécharger (tailles `f08_download_sizes.csv` quand elles sont mesurées) :

| Besoin | Source | Licence | Volume | Remarque |
|---|---|---|---|---|
| Végétation grossière, orographie | ERA5 statique depuis ARCO | Copernicus | 9 Mo | 0,25° : trop grossier pour le voisinage de 5 km |
| Occupation du sol | C3S / ESA CCI 300 m annuel, [CDS](https://cds.climate.copernicus.eu/datasets/satellite-land-cover), 1992-2025 | licences propres au jeu, à accepter sur le compte | **non mesuré** | prendre l'année N-1 |
| Occupation du sol (alternative) | [CORINE 2018](https://land.copernicus.eu/en/products/corine-land-cover/clc2018), 100 m, EEA39 | accès libre avec attribution | **non mesuré** (compte non vérifié) | CLC2018 pour 2019 et après, CLC2012 pour 2018 |
| Relief, pente | [Copernicus DEM GLO-90](https://registry.opendata.aws/copernicus-dem/) | licence Copernicus DEM, accès anonyme | 2,4 Go (664 tuiles) | au-delà de 500 Mo ; lecture partielle possible, non mesurée |
| Population | [GHS-POP R2023A](https://data.jrc.ec.europa.eu/dataset/2ff68a52-5b5b-4a22-8f40-c41da8332cfe) 1 km, époques 2015 et 2020 | avis de réutilisation de la Commission européenne (source à citer) | 643 Mo | 2015 pour les feux avant 2020 |
| Densité de routes | [GRIP4](https://zenodo.org/records/6420961), 5 minutes d'arc | page contradictoire (CC BY 4.0 et CC0) | 3,6 Mo | environ 8 km : cohérent avec un voisinage large |
| Routes fines | OpenStreetMap Europe (Geofabrik) | ODbL (non revérifiée ici) | 35,6 Go | écarté |
| Position de départ (sensibilité) | VIIRS S-NPP, API FIRMS | données NASA, clé requise | **non mesuré** hors ES, PT, GR | local : ES, PT, GR 2019-2023 (le spike Q1 les a obtenus en 403 s) |

Aucun de ces fichiers n'a été téléchargé. WorldCover 10 m (2020 et 2021) est déconseillé : postérieur
aux feux de 2018 et 2019, il porterait leurs cicatrices.

## 7. Découpage

`f09_split_counts.csv`, seuil 500 ha :

| Rôle | Années | Feux | Positifs | Blocs semaine x pays avec un positif | Pays avec 10 positifs ou plus |
|---|---|---|---|---|---|
| Écarté | 2016-2017 | 3 873 | 624 | 233 | 13 |
| Apprentissage | 2018-2021 | 9 440 | 681 | 331 | 16 |
| Validation | 2022-2023 | 5 656 | 411 | 176 | 12 |
| **Holdout gelé** | **2024-2025** | **6 813** | **594** | **235** | **14** |
| Écarté | 2026 | 1 885 | non compté | | |

- 2016-2017 : cartographie incomplète sous 100 ha, taux de base double.
- 2026 : année partielle (dernier feu au 30 juillet), 505 feux encore provisoires, FWI absent après
  avril (`f09_partial_2026.csv`). Elle peut servir plus tard de test prospectif.
- Choix des réglages : plis glissants (`f09_rolling_folds.csv`) testés sur 2021, 2022 et 2023, avec
  219, 270 et 141 positifs, puis réajustement sur 2018-2023 avant l'unique passage sur le holdout.
- Précision : pour un rappel de 0,5, la demi-largeur d'un intervalle à 95 % sur le holdout vaut
  ±0,040 si les 594 positifs étaient indépendants, ±0,064 si seuls les 235 blocs le sont. Ordre de
  grandeur, pas un calcul de puissance : de petits écarts entre modèles ne seront pas tranchés.
- Seuil 1 000 ha : 301, 202 et 310 positifs.

## 8. Références à battre et pièges

### Références (décrites, non calculées)

| Nom | Contenu |
|---|---|
| B0 | taux de base de l'apprentissage, constant (zéro de la compétence de Brier) |
| B1 | FWI du jour J seul : régression logistique sur log(1 + FWI) ; en complément, taux par classe de danger EFFIS |
| B2 | FWI du jour J, mois et pays : même algorithme et même budget de réglage que le modèle complet |
| B3 | climatologie du lieu : part des feux de 500 ha ou plus parmi les feux de la population autour du point, années d'apprentissage seulement, année de la ligne exclue, ramenée vers le taux du pays quand l'effectif est faible |

Leçon du spike Q1 : un critère contre le FWI seul récompense la mémoire du lieu et de la saison. Le
critère décisif devrait opposer le modèle complet **à la meilleure de B2 et B3**, B1 restant la
réponse de lecture à la question posée. Mesures : compétence de Brier, PR-AUC, courbe de fiabilité ;
intervalle par bootstrap de blocs semaine x pays sur la différence ; seuil de décision et règle
d'agrégation des deux années du holdout à écrire avant tout entraînement.

### Pièges et parades

| Piège | Ordre de grandeur | Parade |
|---|---|---|
| Persistance et complexes de feux (`f09_clustering.csv`, 2016-2023) | un autre feu à 10 km dans les 7 jours précédents : 30 % ; à 25 km : 51 % ; le même jour : 24 % et 39 % | aucune variable de feux récents ; bootstrap par blocs ; sensibilité déclarée sur les feux isolés |
| Effet pays (question 2) | taux 2024-2025 de 2,6 % à 16,9 % selon le groupe | pays dans B2 ; scores aussi calculés pays par pays (10 positifs ou plus) |
| Saison (`f09_fires_by_group_month.csv`, 2018-2025) | 44 % des feux de janvier à avril, 47 % de juin à septembre ; de 3 % (Turquie) à 68 % (Centre et Nord) avant mai | mois dans B2 ; sensibilité déclarée juin à septembre ; envisager un filtre sur la végétation naturelle observée avant le feu |
| Changement de cartographie (question 1) | plancher 20 ha puis 1 ha ; taux de 2016-2017 doublé | départ en 2018, filtre à 30 ha |
| Position tirée du périmètre final (question 3) | médiane 0,36 km, p99 4,6 km | disque de 5 km ; sensibilité VIIRS |
| Date de départ (question 3) | première détection le lendemain dans 10,5 % des cas | variante J-1 seul |
| Réanalyse contre prévision | latence d'environ 5 jours | présenter le résultat comme rétrospectif |
| Sélection sur la surface finale | population définie à 30 ha | formuler le résultat comme conditionnel |
| Fuite par les années | climatologie et normalisations | calculs sur les seules années d'apprentissage |
| Holdout déjà vu en partie | voir plus haut | un seul passage, critère commité avant |

## Recommandation

1. Population : périmètres EFFIS de 30 ha ou plus, Europe et Turquie, 2018-2025 (21 909 feux) ; résultat conditionnel à l'atteinte de 30 ha.
2. Cible : surface finale de 500 ha ou plus (7,2 % en apprentissage) ; 1 000 ha en sensibilité.
3. Variables : FWI et météo de J à J-7 (variante J-1), SPEI-3 de la dernière décade close, sol, relief et population sur 5 km, millésimes antérieurs.
4. Interdits : tout champ tiré du périmètre ou publié après J, dont les feux voisins.
5. Découpage : 2018-2021, validation 2022-2023, holdout 2024-2025 gelé (681, 411 et 594 positifs).
6. Critère : battre la meilleure de « FWI, mois, pays » et de la climatologie du lieu, intervalle par blocs semaine x pays ; le FWI seul ne suffit pas.
7. Coût : météo par séries ponctuelles CDS (6,7 Go, 22 à 32 h extrapolées de 6 requêtes), repli ARCO (0,9 To, 9 à 12 h).
8. Statique : relief 2,4 Go et population 0,64 Go (à autoriser), routes 4 Mo, occupation du sol à chiffrer.
9. Incertain : date et lieu réels de départ, nature des feux d'hiver et de printemps, effort de cartographie par pays et par an.
10. Incertain aussi : file CDS à grande échelle, licence GRIP4, volume VIIRS pour l'Europe, puissance limitée pour de petits écarts.
