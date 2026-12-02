# Wildfire EU Study

Les feux de végétation en Europe, de la donnée publique brute au rapport. La v1
était un rapport Power BI descriptif (où l'Europe brûle, quand, quels feux
comptent) ; la v2 pose ce que la v1 ne pouvait pas dire, avec quatre questions
statistiques et leurs limites. Le rapport est en anglais, cette documentation en
français.

## Ce que j'ai trouvé

- **Localiser les débuts de feu** ([Q1](models/q1-ignition-spike.md)) : le critère
  écrit avant l'entraînement n'est pas atteint (gain de Brier de 7,9 % en 2022 pour
  10 % exigés). Le gain du modèle vient du lieu et de l'activité récente, pas de la
  météo. Espagne, Portugal et Grèce, 2019 à 2023 ; ce n'est pas une prévision.
- **Taille des feux rares** ([Q2](models/q2-tail-risk.md)) : niveaux de retour
  publiés pour 6 des 8 pays de l'UE étudiés. Aucun pour le Portugal ni la Grèce ;
  ceux de la Croatie sont publiés alors que la loi y est rejetée par le test
  d'adéquation.
- **Météo et écarts d'une année à l'autre** ([Q3](models/q3-attribution.md)) :
  environ 30 % de la variance interannuelle du log de la surface brûlée d'un pays.
  Les jours de danger et le déficit hydrique de printemps tiennent ; la température
  et la pluie sont indiscernables de zéro. Attribution statistique, pas causale.
- **Escalade des feux** ([Q4](models/q4-escalation.md)) : parmi les feux de 30 ha et plus,
  critère non atteint (conditions manquées : 1, 3) : gain positif sous la barre, G = 0,0246 sur
  2024-2025 pour 0,05 exigés. Sans les variables locales tirées du centroïde du périmètre final,
  le gain disparaît. Question conditionnelle et rétrospective, pas une prévision.

## Ce que contient le dépôt

Trois choses :

- **une plateforme de données** : huit sources publiques ingérées, un lake
  bronze, silver, gold orchestré par Dagster, la gold écrite par dbt sur
  DuckDB, des contrats de données et un test de parité ;
- **un rapport Power BI de 13 pages** : dix pages descriptives, où chaque
  chiffre est une agrégation d'une source citée, et trois pages de modèles ;
- **quatre modèles statistiques** : occurrence des départs de feu (un essai
  pré-enregistré), taille des feux rares, météo et écarts de surface brûlée d'une
  année à l'autre, escalade des feux de 30 à 500 ha (un protocole pré-enregistré, dans
  `notebooks/escalation/`). Chaque table de modèle de Q1 à Q3 est traçable à un run MLflow.

Périodes couvertes : périmètres EFFIS de 2016 à juillet 2026, feux déclarés
en France (BDIFF) depuis 2006.

## Par où commencer

- [Le rapport en images](report.md) : les treize pages, pour qui n'a pas
  Power BI Desktop.
- [Cartes de modèle](models/index.md) : ce que chaque modèle permet de dire,
  avec les limites avant les résultats.
- [Plateforme](platform.md) : couches, assets Dagster, dbt, modèles, et ce
  qui n'est pas matérialisé.
- [Modèle de données](data-model.md) et [Sources](sources.md).
- [Décisions d'architecture](adr/README.md) : une décision par fichier, avec
  les alternatives écartées.
- [Procédures](runbooks/materialise-v2.md) : reconstruire le tout de bout en
  bout, avec la vérification attendue à chaque étape.

Dépôt : [github.com/mastristan/wildfire-eu-study](https://github.com/mastristan/wildfire-eu-study).
