# Carte de modèle : Q4, escalade des feux de 30 à 500 ha

Sources : les fichiers de `notebooks/escalation/out/holdout/` (passage unique, scellé le
2026-12-02, une seule tentative, voir `out/holdout_attempts.csv`) et de
`notebooks/escalation/out/rehearsal/` (développement). Aucun run MLflow n'est cité : voir
Validation.

!!! abstract "En bref"
    **critère non atteint (conditions manquées : 1, 3) : gain positif sous la barre**
    (`holdout/verdict.md`). Sur les feux de 2024 et 2025, un modèle LightGBM qui voit la
    météo réanalysée jusqu'au jour J, l'indice FWI, la sécheresse et les abords du centroïde
    du périmètre final bat la meilleure de trois références simples de 2,5 % de score de
    Brier (G = 0,0246, intervalle à 95 % de 0,0106 à 0,0383), pour une barre pré-enregistrée
    à 5 %. Sans les variables locales tirées du centroïde, le gain disparaît (G = -0,0201).
    **Limite principale : question conditionnelle (le feu a déjà atteint 30 ha) et
    rétrospective (météo du jour J réanalysée, position du périmètre final).** Ce n'est pas
    un outil de prévision.

## Question

Parmi les feux cartographiés par EFFIS qui ont atteint 30 ha, en Europe et en Turquie
(Ukraine et Russie exclues), un modèle qui voit la météo réanalysée jusqu'au jour J, l'indice
FWI, la sécheresse et les abords du point prédit-il mieux ceux qui atteindront 500 ha que la
meilleure de trois références simples ? La question est conditionnelle et rétrospective ;
tout énoncé du résultat doit garder ces deux restrictions.

## Données

- Périmètres de feux EFFIS : 21 909 feux de 30 ha ou plus, 38 pays, `FIREDATE` de 2018 à
  2025. Cible : surface finale de 500 ha ou plus (`PROTOCOL.md`, section 2).
- Découpage : apprentissage 2018-2021 (9 440 feux, 681 positifs) ; validation 2022-2023
  (5 656 feux, 411 positifs) ; **holdout gelé 2024-2025 (6 813 feux, 594 positifs, 8,7 %)**
  (`out/holdout/metrics.csv` pour le holdout, `PROTOCOL.md` pour les autres lignes).
- Variables, 80 colonnes, aucune sélection : météo ERA5 au jour J et aux 7 jours précédents,
  FWI de J-7 à J, SPEI-3, relief, occupation du sol, population et routes sur un disque de 5 km
  autour du centroïde du périmètre final, mois, pays. Les sources et les empreintes sont dans
  `out/data_manifest.csv`.
- Occupation du sol (CORINE) absente en Turquie : les huit colonnes `lc_*` manquent pour
  15,8 % des feux du holdout, contre 10,3 % des années d'ajustement (`holdout/verdict.md`).
  Elles restent manquantes, sans imputation.

## Méthode

1. **Protocole écrit avant le premier entraînement** (`notebooks/escalation/PROTOCOL.md`,
   trois amendements datés, tous avant le passage). Il fixe la population, la cible, les
   références, les métriques, le critère et la rédaction du verdict.
2. **Modèle complet** : LightGBM, classification binaire, grille de 24 combinaisons choisie par
   la log-loss sur trois plis glissants (test 2021, 2022, 2023), réajustement sur 2018-2023,
   moyenne de 10 graines. Ni pondération des classes, ni recalibration.
3. **Références** : B0, taux de base constant ; B2, LightGBM sur FWI du jour J, mois et
   pays ; B3, climatologie du lieu (part de grands feux dans un rayon R, lissée vers celle du
   pays) ; B4, B2 augmenté du score B3. B1 (logistique sur le FWI) et B5 (le modèle complet
   sans le pays ni les variables locales) servent de lecture, jamais au critère.
4. **Gain** : G = 1 - BS_modèle / min(BS_B2, BS_B3, BS_B4), où BS est le score de Brier. Le
   modèle doit battre les trois références ; c'est B4 sur le holdout.
5. **Intervalles** : bootstrap par blocs (semaine ISO x pays, 902 blocs), 10 000 réplicats ;
   second bootstrap par semaine ISO (S5).
6. **Critère (formulation A)** : atteint si les quatre conditions tiennent : (1) G réuni
   ≥ 0,05 ; (2) la plus basse des deux bornes basses de G réuni > 0 ; (3) G ≥ 0,02 sur 2024 et
   sur 2025 séparément ; (4) BS du modèle < BS de B0.
7. **Variantes** (elles ne décident pas du critère) : J-1 (météo de J-7 à J-1 seulement),
   NS (sans les 13 colonnes statiques), PP (avec la météo de J+1 et J+2).

## Validation

- **Passage unique** : une commande, lancée depuis un arbre propre, qui refuse de démarrer si
  `out/holdout/` existe. Les métriques du holdout ne sont écrites qu'à la fin. Une
  seule tentative est enregistrée.
- **Répétition à blanc** sur 2022-2023 avec apprentissage 2018-2021, avant le passage
  (`out/rehearsal/`). Ses scores ont servi au réglage et à l'exploration : ils sont
  optimistes et ne sont pas un test.
- **Contrôles** : étiquettes permutées, compétence de Brier de -0,0069 sur le holdout
  (`holdout/checks.csv`) ; données synthétiques à réponse connue (`m10_synthetic.py`) ;
  manifeste de données par empreintes ; absence de fuite listée par colonne (`f04_leakage.py`).
- **Tests** : `tests/test_escalation_*.py`. Ceux qui lisent les données locales sautent
  quand elles sont absentes (CI comprise).
- **MLflow** : le développement a été journalisé par `m11_mlflow.py` (expérience
  `escalation-development`, un run par analyse). Ce magasin est local, hors du dépôt, et
  n'enregistre que le développement, pas le holdout. La carte ne cite donc aucun `run_id` :
  tous ses chiffres viennent des CSV versionnés.

![Gain G du passage unique, par année et pour les variantes, face à la barre de 0,05](../img/models/q4_gain.png)

## Limites

Reprises de `holdout/verdict.md` :

- résultat conditionnel à l'atteinte de 30 ha ;
- rétrospectif : réanalyse, météo et FWI du jour J supposés connus ;
- position et variables locales tirées du centroïde du périmètre final ;
- `FIREDATE` incertaine (première détection le lendemain dans 10,5 % des cas contrôlés, sur
  2019-2023 ; 2018 non contrôlé) ;
- occupation du sol manquante en Turquie (10,3 % des feux de 2018-2023, 15,8 % de 2024-2025,
  avec 1 feu moldave) ;
- maturité inégale des étiquettes (périmètres 2016-2021 retraités en bloc plus tard, 2024-2025
  récents) ;
- effort de cartographie variable par pays et par an ;
- Ukraine, Russie, Afrique du Nord et Levant hors champ ;
- deux années de test ;
- feux groupés dans le temps et l'espace ;
- millésimes statiques estimés après coup par leurs producteurs.

Deux précisions pour la lecture. La sélection à 30 ha utilise la surface finale du feu, et la
réanalyse ERA5 n'est pas disponible le jour même : le modèle ne peut pas servir de prévision.
Les intervalles ne réajustent pas les modèles, la variance d'apprentissage n'y est pas.

## Résultats

**Verdict, repris mot pour mot : critère non atteint (conditions manquées : 1, 3) : gain
positif sous la barre.**

Les quatre conditions (`holdout/verdict.md`, `holdout/gains.csv`, `holdout/metrics.csv`) :

| Condition | Valeur observée | Tenue |
|---|---|---|
| 1. G réuni ≥ 0,05 | 0,0246 | non |
| 2. plus basse borne basse de G réuni > 0 | 0,0065 (bootstrap par semaine ISO ; 0,0106 par semaine x pays) | oui |
| 3. G ≥ 0,02 en 2024 et en 2025 | 2024 : 0,0076 ; 2025 : 0,0362 | non (2024) |
| 4. BS modèle < BS B0 | 0,07079 contre 0,07981 | oui |

G réuni 2024-2025 : **0,0246 [0,0106 ; 0,0383]** (semaine x pays), [0,0065 ; 0,0400] (semaine
ISO, S5). Par année : 2024, 0,0076 [-0,0135 ; 0,0270] ; 2025, 0,0362 [0,0182 ; 0,0546]. La
formulation B (lecture, sans effet sur le verdict) n'est pas atteinte non plus.

Scores de Brier sur 2024-2025 (`holdout/metrics.csv`), 6 813 feux, 594 positifs :

| Modèle | Brier | Compétence face à B0 | PR-AUC |
|---|---|---|---|
| B0, taux de base | 0,07981 | 0 | 0,0872 |
| B2, FWI, mois, pays | 0,07382 | 0,0750 | 0,2246 |
| B3, climatologie du lieu | 0,07687 | 0,0368 | 0,1793 |
| B4, B2 et climatologie | 0,07258 | 0,0905 | 0,2435 |
| **Modèle complet** | **0,07079** | **0,1129** | **0,2855** |

Le modèle complet fait mieux que chaque référence au sens du Brier et de la PR-AUC, mais de
peu au Brier : la meilleure référence (B4) en prend déjà l'essentiel.

**Ce que montre NS.** Sans les 13 colonnes statiques (relief, occupation du sol, population,
routes), tirées d'un disque de 5 km autour du **centroïde du périmètre final**, G vaut
**-0,0201 [-0,0345 ; -0,0072]** : le modèle fait alors moins bien que les références, intervalle
compris. Le peu de gain observé tient aux variables locales, qui dépendent de la position du
périmètre final et non d'un point de départ connu. La mention « porté par les variables locales
tirées du centroïde du périmètre final » du protocole ne s'imprime que si le critère est
atteint ; il ne l'est pas, mais la lecture reste la même.

**J-1 : 0,0241 [0,0082 ; 0,0404].** Sans la météo du jour J, le gain est quasi inchangé.

**PP : 0,0275 [0,0132 ; 0,0417], limite haute rétrospective.** Avec la météo de J+1 et J+2,
postérieure au départ, le gain monte à peine. PP n'est pas une prédiction et ne peut pas faire
atteindre le critère.

Autres sensibilités, G réuni (`holdout/sensitivities.csv`) :

| Sensibilité | Feux | Positifs | G | Intervalle à 95 % |
|---|---|---|---|---|
| S1, cible à 1 000 ha | 6 813 | 310 | 0,0073 | [-0,0100 ; 0,0248] |
| S2, juin à septembre | 3 882 | 480 | 0,0285 | [0,0114 ; 0,0440] |
| S3, feux isolés à 10 km | 4 211 | 407 | 0,0288 | [0,0116 ; 0,0459] |
| S3, feux isolés à 25 km | 2 840 | 259 | 0,0333 | [0,0125 ; 0,0539] |
| S6, sans la Turquie | 5 711 | 503 | 0,0303 | [0,0148 ; 0,0456] |

Aucune ne décide du critère. S4 (position VIIRS au lieu du centroïde) n'a de volet qu'en
développement, Espagne, Portugal et Grèce (1 412 feux, 170 positifs) : le gain y change de
0,0035 [-0,0097 ; 0,0169] entre les deux positions (`out/s4_results.csv`).

**Calibration** (`holdout/calibration_recalibrated.csv`, `holdout/metrics.csv`) : le modèle
sous-estime un peu les grands feux (positifs observés sur prédits : 1,13). Après recalage
d'intercept sur le holdout, G passe de 0,0246 à 0,0264, soit le même ordre de grandeur.

**Développement 2022-2023, pour mémoire, ce n'est pas le verdict.** Avec apprentissage
2018-2021, G vaut 0,0555 [0,0397 ; 0,0708] (2022 : 0,0584 ; 2023 : 0,0499 ;
`out/rehearsal/gains.csv`). Ces années ont servi à régler le modèle et à explorer : le chiffre
est optimiste. Sur le holdout, le gain n'est que de 0,0246. Dans cette même répétition, NS
donnait encore 0,0245 (`out/rehearsal/gains.csv`), contre -0,0201 sur le holdout.

À prendre ainsi : sur deux années de test, un gain positif et réel au sens de l'intervalle,
mais sous la barre fixée à l'avance, porté par des variables locales tirées du périmètre final.
Pas une prévision de l'escalade d'un feu.

## Reproduire

Les chiffres ci-dessus se relisent dans les CSV versionnés, sans données locales :

```bash
uv run python -c "import pandas as pd; O='notebooks/escalation/out/holdout/'; g=pd.read_csv(O+'gains.csv'); print(g[g.analysis.isin(['main','j1','ns','pp'])][['analysis','scope','gain','low_week_country','high_week_country']].round(4).to_string()); print(open(O+'verdict.md', encoding='utf-8').read().split(chr(10))[4])"
```

La figure se reconstruit depuis `gains.csv`, sans recalcul :

```bash
uv run python scripts/model_figures.py --only q4
```

Refaire les calculs demande les extractions locales (météo ERA5, couches statiques, périmètres
EFFIS), hors du dépôt. L'ordre des scripts est dans `notebooks/escalation/README.md`. Le
passage unique ne se relance pas : `m08_run.py pass` refuse de démarrer si `out/holdout/`
existe, et la carte décrit ce passage, pas un autre.
