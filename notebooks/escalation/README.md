# Escalade : ordre des scripts

Étude pré-enregistrée sur les feux EFFIS de 30 ha et plus : lesquels atteindront 500 ha ?
Le résultat et ses limites sont dans la [carte de modèle Q4](../../docs/models/q4-escalation.md) ;
cette page ne donne que l'ordre d'exécution. Les scripts s'appellent depuis la racine du dépôt
(`uv run python notebooks/escalation/<script>.py`) et lisent des extractions locales, hors du
dépôt (chemins `WILDFIRE_*` de `src/lake.py`). Les sorties (`out/`) sont versionnées.

Documents : [FEASIBILITY.md](FEASIBILITY.md) (comptages avant tout modèle),
[PROTOCOL.md](PROTOCOL.md) (protocole pré-enregistré et ses amendements),
[EXPLORATORY.md](EXPLORATORY.md) (journal des essais exploratoires).

## 1. Faisabilité (`f01` à `f09`)

Comptages, taux de base, couverture et coûts, sans aucun modèle : population (`f01`), cible
(`f02`), date et position de départ (`f03`), fuites possibles (`f04`), météo (`f05` à `f07`),
variables statiques (`f08`), risques du découpage (`f09`). Ordre numérique ; `f06` et `f07`
demandent les sorties de `f05`, `f08` celles de `f06`.

## 2. Extractions (`e01`, `e02`)

- Météo au point de départ : `e01_weather_cds.py` (séries horaires ERA5), `e01_weather_build.py`
  (table journalière de J-7 à J+2), `e01_weather_check.py`.
- Variables statiques : `e02_static_download.py`, `e02_static_build.py`, `e02_static_check.py`.

## 3. Modèle (`m00` à `m14`)

`m00` à `m07` sont des modules (constantes du protocole, variables, références, modèle,
métriques, verrou du holdout, pipeline, analyses exploratoires). Les scripts à lancer :

1. `m09_pretraining.py checks`, puis `manifest` : contrôles consignés et empreintes des données,
   avant le premier entraînement. `verify` les revérifie.
2. `m10_synthetic.py` : le pipeline sur des feux synthétiques à réponse connue.
3. `m08_run.py rehearsal` : répétition à blanc, apprentissage 2018-2021, évaluation 2022-2023.
   Écrit `out/rehearsal/`.
4. `m12_viirs_positions.py`, `m13_viirs_features.py download` puis `features`,
   `m14_viirs_s4.py tune` puis `score` : sensibilité S4 (position VIIRS), en développement.
5. `m11_mlflow.py` : journalise la répétition dans un MLflow local (facultatif).
6. `m08_run.py pass --single-pass` : le passage unique sur 2024-2025. **Déjà fait, ne se relance
   pas** : il refuse de démarrer si `out/holdout/` existe. Écrit `out/holdout/`, dont
   `verdict.md`.
