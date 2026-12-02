# Contrôles consignés avant le premier entraînement

Produit par `m09_pretraining.py checks`. Aucun modèle ajusté, aucune variable croisée avec la cible ; 2024-2025 n'apparaissent qu'en comptages (feux, pays, manquants).

## 1. Date de J

Reprise de `out/f03_viirs_date_offset.csv` (FEASIBILITY.md) : Espagne, Portugal et Grèce, 2019-2023, jour de la première détection VIIRS S-NPP (UTC) moins la date de `FIREDATE`, dans une fenêtre de 5 jours. `none_in_window` : aucune détection dans la fenêtre.

| first_detection_offset_days | n | share |
|---|---|---|
| -5 | 10 | 0.0033 |
| -4 | 22 | 0.0072 |
| -3 | 18 | 0.0059 |
| -2 | 18 | 0.0059 |
| -1 | 36 | 0.0118 |
| 0 | 1806 | 0.5919 |
| 1 | 320 | 0.1049 |
| 2 | 21 | 0.0069 |
| 3 | 10 | 0.0033 |
| 4 | 7 | 0.0023 |
| 5 | 3 | 0.0010 |
| none_in_window | 780 | 0.2557 |

Fuseau supposé : EFFIS ne documente pas celui de `FIREDATE` ; la date est prise telle quelle et comparée à la date d'acquisition VIIRS en UTC. Limite : 2018 n'est pas couvert par ces sorties.

## 2. Population et découpage (C4)

21909 feux ; `fire_id` unique ; effectifs de toutes les périodes et positifs de 2018-2023 égaux au tableau de la section 2 du protocole (le programme échoue sinon). La cible de 2024-2025 n'est pas lue : ses positifs sont vérifiés pendant le passage.

| période | feux | positifs 500 ha | positifs 1000 ha |
|---|---|---|---|
| 2018-2021 | 9440 | 681 | 301 |
| 2022-2023 | 5656 | 411 | 202 |
| 2024-2025 | 6813 | non lus | non lus |

### Feux par pays (code EFFIS), comptages sans cible

| country_key | 2018-2021 | 2022-2023 | 2024-2025 |
|---|---|---|---|
| AL | 359 | 160 | 303 |
| AT | 3 | 10 | 2 |
| BA | 656 | 348 | 308 |
| BE | 10 | 6 | 3 |
| BG | 163 | 154 | 223 |
| CH | 0 | 3 | 0 |
| CY | 41 | 21 | 20 |
| CZ | 0 | 1 | 0 |
| DE | 54 | 39 | 47 |
| DK | 9 | 8 | 6 |
| EE | 7 | 3 | 0 |
| ES | 972 | 864 | 569 |
| FI | 16 | 7 | 12 |
| FR | 672 | 509 | 413 |
| GB | 317 | 192 | 192 |
| GR | 257 | 122 | 153 |
| HR | 215 | 162 | 45 |
| HU | 18 | 45 | 10 |
| IE | 95 | 51 | 34 |
| IT | 1616 | 1015 | 994 |
| LT | 5 | 3 | 0 |
| LV | 9 | 4 | 1 |
| MD | 0 | 0 | 1 |
| ME | 461 | 141 | 278 |
| MK | 258 | 82 | 217 |
| MT | 2 | 0 | 0 |
| NL | 5 | 7 | 4 |
| NO | 43 | 41 | 35 |
| PL | 8 | 7 | 5 |
| PT | 612 | 426 | 382 |
| RO | 662 | 779 | 821 |
| RS | 293 | 123 | 413 |
| SE | 85 | 9 | 17 |
| SI | 4 | 5 | 2 |
| SK | 2 | 4 | 1 |
| TR | 1346 | 237 | 1102 |
| XK | 165 | 68 | 200 |

### Équilibre des classes par groupe de pays, 2018-2023

Aucun croisement nouveau : lignes reprises de `out/f02_rates_by_period_group.csv`, publié par la faisabilité avant le protocole. Le détail par pays n'est pas calculé avant le premier entraînement (aucun contrôle consigné ne touche la cible).

| period | group | n | pos_ge500 | rate_ge500 | pos_ge1000 | rate_ge1000 |
|---|---|---|---|---|---|---|
| train_2018_2021 | balkans_grece | 3493 | 327 | 0.0936 | 146 | 0.0418 |
| train_2018_2021 | france_italie | 2290 | 93 | 0.0406 | 30 | 0.0131 |
| train_2018_2021 | iberie | 1584 | 104 | 0.0657 | 46 | 0.0290 |
| train_2018_2021 | nord_centre | 686 | 50 | 0.0729 | 24 | 0.0350 |
| train_2018_2021 | turquie_chypre | 1387 | 107 | 0.0771 | 55 | 0.0397 |
| valid_2022_2023 | balkans_grece | 2144 | 180 | 0.0840 | 82 | 0.0382 |
| valid_2022_2023 | france_italie | 1524 | 70 | 0.0459 | 31 | 0.0203 |
| valid_2022_2023 | iberie | 1290 | 122 | 0.0946 | 76 | 0.0589 |
| valid_2022_2023 | nord_centre | 440 | 17 | 0.0386 | 5 | 0.0114 |
| valid_2022_2023 | turquie_chypre | 258 | 22 | 0.0853 | 8 | 0.0310 |

## 3. Pays Natural Earth contre code EFFIS

| période | feux | pays différent du code EFFIS |
|---|---|---|
| 2018-2021 | 9440 | 112 |
| 2022-2023 | 5656 | 76 |
| 2024-2025 | 6813 | 71 |

Paires (code EFFIS -> pays Natural Earth au centroïde, sinon polygone le plus proche) :

| paire | 2018-2021 | 2022-2023 | 2024-2025 |
|---|---|---|---|
| AL -> GR | 4 | 2 | 6 |
| AL -> MK | 1 | 0 | 0 |
| AL -> XK | 7 | 1 | 4 |
| BA -> HR | 1 | 5 | 0 |
| BA -> ME | 13 | 7 | 11 |
| BA -> RS | 2 | 3 | 0 |
| BG -> GR | 0 | 1 | 1 |
| BG -> MK | 0 | 0 | 1 |
| BG -> RO | 0 | 2 | 1 |
| BG -> TR | 0 | 1 | 0 |
| ES -> FR | 8 | 5 | 4 |
| ES -> PT | 0 | 1 | 0 |
| FR -> ES | 2 | 1 | 0 |
| GR -> AL | 0 | 0 | 1 |
| GR -> MK | 0 | 1 | 0 |
| HR -> BA | 12 | 15 | 6 |
| HU -> AT | 0 | 1 | 0 |
| IE -> GB | 0 | 0 | 1 |
| IT -> SI | 0 | 2 | 0 |
| ME -> HR | 0 | 2 | 0 |
| ME -> RS | 4 | 1 | 3 |
| MK -> BG | 2 | 0 | 1 |
| MK -> GR | 0 | 0 | 1 |
| MK -> XK | 4 | 1 | 1 |
| PT -> ES | 15 | 13 | 8 |
| RO -> BG | 15 | 6 | 2 |
| RO -> RS | 12 | 2 | 7 |
| RS -> BG | 1 | 0 | 1 |
| RS -> ME | 1 | 0 | 0 |
| RS -> MK | 1 | 1 | 0 |
| RS -> RO | 1 | 0 | 0 |
| RS -> XK | 1 | 0 | 8 |
| SI -> HR | 0 | 1 | 0 |
| XK -> ME | 2 | 0 | 0 |
| XK -> RS | 3 | 1 | 3 |

## 4. Manquants par colonne (section 4)

### Variables statiques, mois, pays

`lc_other` est la colonne de bouclage : citée ici, jamais dans un modèle.

| colonne | manquants 2018-2023 | part 2018-2023 | manquants 2024-2025 | part 2024-2025 | plus de 20 % | écart > 5 points |
|---|---|---|---|---|---|---|
| elev_mean | 0 | 0.0000 | 0 | 0.0000 | non | non |
| elev_std | 0 | 0.0000 | 0 | 0.0000 | non | non |
| slope_mean | 0 | 0.0000 | 0 | 0.0000 | non | non |
| lc_broadleaf | 1552 | 0.1028 | 1076 | 0.1579 | non | oui |
| lc_conifer | 1552 | 0.1028 | 1076 | 0.1579 | non | oui |
| lc_mixed | 1552 | 0.1028 | 1076 | 0.1579 | non | oui |
| lc_shrub_sclero | 1552 | 0.1028 | 1076 | 0.1579 | non | oui |
| lc_transitional | 1552 | 0.1028 | 1076 | 0.1579 | non | oui |
| lc_grass | 1552 | 0.1028 | 1076 | 0.1579 | non | oui |
| lc_agri | 1552 | 0.1028 | 1076 | 0.1579 | non | oui |
| lc_artificial | 1552 | 0.1028 | 1076 | 0.1579 | non | oui |
| pop_sum | 0 | 0.0000 | 0 | 0.0000 | non | non |
| road_density | 0 | 0.0000 | 0 | 0.0000 | non | non |
| lc_other | 1552 | 0.1028 | 1076 | 0.1579 | non | oui |
| month | 0 | 0.0000 | 0 | 0.0000 | non | non |
| pays | 0 | 0.0000 | 0 | 0.0000 | non | non |

### SPEI-3 (dernière décade close strictement avant J)

| colonne | manquants 2018-2023 | part 2018-2023 | manquants 2024-2025 | part 2024-2025 | plus de 20 % | écart > 5 points |
|---|---|---|---|---|---|---|
| spei3 | 36 | 0.0024 | 33 | 0.0048 | non | non |

### FWI au point de grille le plus proche, avant substitution

| colonne | manquants 2018-2023 | part 2018-2023 | manquants 2024-2025 | part 2024-2025 | plus de 20 % | écart > 5 points |
|---|---|---|---|---|---|---|
| fwi_jm7 | 49 | 0.0032 | 22 | 0.0032 | non | non |
| fwi_jm6 | 49 | 0.0032 | 22 | 0.0032 | non | non |
| fwi_jm5 | 49 | 0.0032 | 22 | 0.0032 | non | non |
| fwi_jm4 | 49 | 0.0032 | 22 | 0.0032 | non | non |
| fwi_jm3 | 49 | 0.0032 | 22 | 0.0032 | non | non |
| fwi_jm2 | 49 | 0.0032 | 22 | 0.0032 | non | non |
| fwi_jm1 | 49 | 0.0032 | 22 | 0.0032 | non | non |
| fwi_j0 | 49 | 0.0032 | 22 | 0.0032 | non | non |
| fwi_jp1 | 49 | 0.0032 | 22 | 0.0032 | non | non |
| fwi_jp2 | 49 | 0.0032 | 22 | 0.0032 | non | non |

### FWI après substitution (point valide le plus proche à la même date)

| colonne | manquants 2018-2023 | part 2018-2023 | manquants 2024-2025 | part 2024-2025 | plus de 20 % | écart > 5 points |
|---|---|---|---|---|---|---|
| fwi_jm7 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm6 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm5 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm4 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm3 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_j0 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jp1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jp2 | 0 | 0.0000 | 0 | 0.0000 | non | non |

Valeurs demandées : 710 ; remplies : 710 ; distance la plus grande entre le centroïde et le point retenu : 71.6 km.

## 5. Occupation du sol en Turquie

| période | feux | sans occupation du sol | part | feux TR | TR sans occupation du sol | autres pays |
|---|---|---|---|---|---|---|
| 2018-2023 | 15096 | 1552 | 0.1028 | 1583 | 1552 | aucun |
| 2024-2025 | 6813 | 1076 | 0.1579 | 1102 | 1075 | MD 1 |

Écart entre 2024-2025 et 2018-2023 : 5.5 points, au-delà de la tolérance de 5 points. La règle de la section 4 du protocole s'applique (passage avec les manquants, verdict qui le dit, sensibilité S6), sauf rasters CORINE officiels couvrant la Turquie avant le premier entraînement (amendement 3).

## 6. Contrôles automatiques sur les données disponibles

- C3 : millésime d'occupation du sol strictement avant l'année du feu et époque de population non postérieure : vérifiés sur la table statique.
- C4 : bijection de `fire_id` entre la table statique et les 21 909 feux : vérifiée.

## 7. Météo, FWI et SPEI-3 livrés

C2 (date = J + décalage), C3 (SPEI-3) et C4 (bijection) vérifiés. FWI après substitution : 710 valeurs remplies sur 710 manquantes.

| colonne | manquants 2018-2023 | part 2018-2023 | manquants 2024-2025 | part 2024-2025 | plus de 20 % | écart > 5 points |
|---|---|---|---|---|---|---|
| tmax_jm7 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_jm7 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_jm7 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_jm7 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_jm7 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_jm7 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_jm7 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm7 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmax_jm6 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_jm6 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_jm6 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_jm6 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_jm6 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_jm6 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_jm6 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm6 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmax_jm5 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_jm5 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_jm5 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_jm5 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_jm5 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_jm5 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_jm5 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm5 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmax_jm4 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_jm4 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_jm4 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_jm4 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_jm4 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_jm4 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_jm4 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm4 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmax_jm3 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_jm3 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_jm3 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_jm3 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_jm3 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_jm3 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_jm3 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm3 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmax_jm2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_jm2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_jm2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_jm2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_jm2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_jm2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_jm2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmax_jm1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_jm1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_jm1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_jm1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_jm1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_jm1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_jm1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jm1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmax_j0 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_j0 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_j0 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_j0 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_j0 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_j0 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_j0 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_j0 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmax_jp1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_jp1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_jp1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_jp1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_jp1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_jp1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_jp1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jp1 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmax_jp2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| tmean_jp2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| rh_min_jp2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_mean_jp2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| wind10_max_jp2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| gust_max_jp2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| precip_sum_jp2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| fwi_jp2 | 0 | 0.0000 | 0 | 0.0000 | non | non |
| spei3 | 36 | 0.0024 | 33 | 0.0048 | non | non |

Colonnes absentes : aucune.

Variante PP : possible.

Colonnes par modèle (C1) : full 80, full_j1 72, full_ns 67, full_pp 96, b2 3, b2_j1 3, b2_pp 5, b4 4, b4_j1 4, b4_pp 6, b5 66.
