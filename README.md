# wildfire-eu-study

[![CI](https://github.com/MasTristan/wildfire-eu-study/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MasTristan/wildfire-eu-study/actions/workflows/ci.yml)
[![Docs](https://github.com/MasTristan/wildfire-eu-study/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/MasTristan/wildfire-eu-study/actions/workflows/docs.yml)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Les feux de végétation en Europe, de la donnée publique brute à un rapport
Power BI de 13 pages et à quatre modèles publiés avec leurs limites.

La v1 était un rapport descriptif (où l'Europe brûle, quand, quels feux
comptent) ; la v2 pose ce que la v1 ne pouvait pas dire (peut-on localiser les
débuts de feu, quelle taille ont les feux rares, quelle part des écarts d'une
année à l'autre va avec la météo, un feu de 30 ha atteindra-t-il 500 ha), sur une plateforme Dagster, dbt sur DuckDB
et MLflow. Le rapport Power BI est en anglais, la documentation en français.

![Page « Scale » : 11,3 millions d'hectares brûlés en Europe de 2016 à juillet 2026](docs/img/report-scale.png)

## Ce que j'ai trouvé

| Question | Réponse courte | Ce qu'il ne faut pas en conclure |
|---|---|---|
| **Q1.** Un modèle qui voit plus que l'indice météo localise-t-il mieux les débuts de feu ? ([carte](docs/models/q1-ignition-spike.md)) | **Le critère écrit avant l'entraînement n'est pas atteint** : gain de Brier de 7,9 % en 2022 pour 10 % exigés (13,0 % en 2023, mais il fallait les deux années). À l'échelle maille x jour, la classe de danger officielle localise à peine mieux que le hasard. Le gain du modèle vient du lieu et de l'activité récente, pas de la météo : ajouter ERA5 et la sécheresse n'améliore le Brier que de 1,6 % et 0,6 %. | Ce n'est pas une prévision opérationnelle : le modèle apprend surtout la persistance, sur des périmètres connus avec retard. Espagne, Portugal et Grèce, 2019 à 2023 seulement. |
| **Q2.** Quelle taille ont les feux rares ? ([carte](docs/models/q2-tail-risk.md)) | **Niveaux de retour à 10 et 20 ans publiés pour 6 des 8 pays de l'UE étudiés**, avec leurs intervalles. La queue ajustée est lourde dans les 8, mais pour la Bulgarie, la Croatie et la Roumanie l'intervalle ne la distingue pas d'une exponentielle. La loi est rejetée par le test d'adéquation pour 3 pays : Portugal, Grèce et Croatie (p = 0,030). | **Pas de niveau de retour pour le Portugal ni la Grèce** : forme au-dessus de 1 et loi rejetée, un chiffre serait une extrapolation sans appui. La Croatie reste publiée, la règle de publication (forme sous 1) ayant été fixée avant le test : à lire avec cette réserve. Dix ans de registre, forme sensible au seuil, intervalles larges. |
| **Q3.** Quelle part des écarts d'une année à l'autre (log de la surface) va avec la météo de la saison ? ([carte](docs/models/q3-attribution.md)) | **Environ 30 % de la variance interannuelle du log de la surface d'un pays.** Deux effets tiennent dans toutes les variantes : le déficit hydrique de printemps et les jours de danger élevé, dont 10 de plus vont avec une surface x 1,30 (x 1,35 par écart-type intra-pays ; version fréquentiste). | **Température et pluie sont indiscernables de zéro** une fois les jours de danger pris en compte. Attribution statistique, pas causale, et pas une part d'hectares. |
| **Q4.** Parmi les feux qui ont atteint 30 ha, peut-on prédire ceux qui atteindront 500 ha mieux que la meilleure référence simple ? ([carte](docs/models/q4-escalation.md)) | **Critère non atteint (conditions manquées : 1, 3) : gain positif sous la barre.** Sur 2024-2025, le modèle bat la meilleure référence de 2,5 % de Brier (G = 0,0246, intervalle de 0,0106 à 0,0383) pour 5 % exigés, et 0,0076 en 2024 pour 2 % exigés chaque année. Sans les variables locales tirées du centroïde du périmètre final, le gain disparaît (G = -0,0201). | Question conditionnelle (30 ha déjà atteints) et rétrospective (météo réanalysée du jour J, position du périmètre final) : pas une prévision. Deux années de test. En développement sur 2022-2023, G valait 0,0555 : ce n'est pas le verdict. |

Une revue critique interne, menée avant la version 2.0, a changé des
résultats : le multiplicateur des jours de danger de Q3 est passé de x 3,06 à
x 1,35, le niveau à 10 ans du Portugal (286 596 ha, 4,2 fois le plus gros feu
observé) n'est plus publié, et Q2 est passé de 20 pays estimés à 8 publiés. Le
détail est dans la section « Corrections après revue » des cartes
[Q2](docs/models/q2-tail-risk.md) et [Q3](docs/models/q3-attribution.md).

| Queue des tailles de feu | Attribution à la météo | Validation du modèle d'occurrence |
|---|---|---|
| ![Page « Tail risk »](docs/img/report-tail-risk.png) | ![Page « Attribution »](docs/img/report-attribution.png) | ![Page « Validation »](docs/img/report-validation.png) |

| Où l'Europe brûle | La France, à la commune et à la cause |
|---|---|
| ![Page « Where »](docs/img/report-where.png) | ![Page « France »](docs/img/report-france.png) |

Les treize pages du rapport sont visibles sans Power BI dans
[docs/report.md](docs/report.md).

## Les règles du projet

- **La couche descriptive ne contient aucun modèle.** Dix pages factuelles, où
  chaque chiffre agrège une source citée ; les trois pages de modèles sont
  séparées et nommées comme telles.
- **Un critère s'écrit avant le calcul.** Le seuil de Q1, les analyses
  exploratoires et la règle qui dit qu'un effet de Q3 est robuste ont été
  commités avant d'être exécutés. Un critère non atteint est publié comme tel.
- **Une donnée absente reste nulle.** Jamais de zéro de remplissage ni
  d'interpolation. `precip_anomaly` est nulle en climat aride parce qu'un
  écart en pourcentage à une normale quasi nulle est un artefact de division.
- **Deux sources qui divergent sont montrées toutes les deux.** BDIFF compte
  les feux déclarés en France, EFFIS cartographie des périmètres au-dessus
  d'un seuil de détection : les deux ne sont jamais additionnés.
- **Une corrélation ne s'affiche jamais sans son horizon commun**, et elle
  est masquée sous dix points d'observation.
- **Chaque table de modèle porte l'identifiant du run MLflow qui l'a
  écrite**, et un test échoue si une carte de modèle cite un autre run.

## Architecture

```
sources publiques (EFFIS, BDIFF, FIRMS, GWIS, Copernicus CDS et EWDS, EDO)
   |   src/ingest/           une source par module, téléchargements reprenables
   v
bronze   data/raw, data/interim      brut tel que reçu
   |   src/transform/        dimensions conformes, faits au grain naturel
   v
silver   data/processed              une table par source, contrat pandera à l'écriture
   |   dbt/ (DuckDB)         13 modèles SQL, tests de grain et de non-mélange des sources
   v
gold     data/lake/gold/star         schéma en étoile lu par Power BI
   |   src/models/           Q1, Q2, Q3, un run MLflow par table
   v
gold     data/lake/gold/model_out    sorties de modèles, lues par 3 pages du rapport
```

Dagster orchestre le tout (`src/orchestration/`, 46 assets, lignage de bout
en bout). Le modèle sémantique Power BI est écrit en TMDL : une constellation
de faits à grains distincts, des dimensions conformes, des relations 1 vers
plusieurs à filtre simple uniquement.

- [docs/platform.md](docs/platform.md) : couches, assets, dbt, modèles.
- [ARCHITECTURE.md](ARCHITECTURE.md) : les frontières entre couches et leur
  raison d'être.
- [docs/adr/](docs/adr/README.md) : dix décisions d'architecture, avec les
  alternatives écartées.
- [docs/models/](docs/models/index.md) : les cartes de modèle.
- [docs/data-model.md](docs/data-model.md) et
  [docs/sources.md](docs/sources.md) : modèle de données et catalogue des
  sources.

![Lignage Dagster, du brut aux sorties de modèles](docs/img/dagster-lineage.png)

## Ce qui est construit, et ce qui ne l'est pas

| Élément | État |
|---|---|
| Ingestion des 8 sources, silver, gold par dbt | matérialisé sur les données réelles |
| Parité avec la v1 | la gold reproduit la v1 valeur pour valeur, vérifié par `tests/test_gold_parity.py` ; deux écarts volontaires, documentés dans `docs/data-model.md` |
| Rapport Power BI | 13 pages, ouvertes et vérifiées dans Power BI Desktop |
| Modèles Q1 (spike), Q2, Q3 | matérialisés, tracés dans MLflow, une carte chacun |
| Modèle Q4 (escalade) | étude pré-enregistrée dans `notebooks/escalation/`, passage unique sur 2024-2025 fait, sorties commitées, une carte |
| Feature store maille x jour à l'échelle de l'Europe | code et tests présents, **non matérialisé** : abandonné avec l'extension de Q1 ([ADR 0009](docs/adr/0009-q1-scope-after-reduced-go.md)) |
| Prévision quotidienne | **abandonnée** : elle était conditionnée à un critère Q1 atteint |
| Distribution des données | sorties de modèles dans le dépôt, schéma en étoile en asset de la release `v2.0` ; données brutes **non distribuées** : les reconstruire demande les comptes cités plus bas |
| Site de documentation | publié sur [mastristan.github.io/wildfire-eu-study](https://mastristan.github.io/wildfire-eu-study/), reconstruit à chaque changement de `docs/` sur `main` |

## Démarrage

Les versions sont verrouillées dans `uv.lock` ; `requirements.txt` en est un
export pour qui préfère pip.

```bash
uv sync          # ou : pip install -r requirements.txt
make check       # les contrôles de la CI, sans données locales : ruff (dépôt),
                 # mypy (src, tests, scripts), dbt parse, pytest (dont la
                 # cohérence des pages Power BI), site en mode strict,
                 # requirements.txt à jour
```

Les tests passent sans réseau et sans données brutes : ceux qui ont besoin
du schéma en étoile se sautent. Les sorties des trois modèles sont commitées
(`data/lake/gold/model_out/`, moins de 300 Ko, et `notebooks/spike_q1/out/`), de même que celles de Q4 (`notebooks/escalation/out/`) :
les commandes « Reproduire » des cartes les relisent sur un clone neuf, sauf
celles qui demandent le schéma en étoile ou le suivi MLflow local (non
distribué). La CI vérifie que chaque carte cite le run de ses tables.

Pour ouvrir le rapport ou faire tourner les tests de données sans rien
reconstruire, le schéma en étoile est publié avec la release `v2.0` (5 Mo) :

```bash
make fetch-data      # ou : uv run python scripts/fetch_release_data.py
uv run pytest -q tests/test_gold_parity.py tests/test_powerbi_model.py
```

Le script télécharge aussi la référence de parité de la v1 et refuse un
fichier dont l'empreinte ne correspond pas au manifeste commité.

Dans Power BI Desktop, un seul chemin est à régler : le paramètre `DataFolder`
(`powerbi/WildfireEU.SemanticModel/definition/expressions.tmdl`, ou Accueil >
Transformer les données > Gérer les paramètres), à pointer sur le dossier
`data\lake\gold\star`. Les pages de modèles lisent le dossier voisin
`gold\model_out`. Le fichier contient alors un chemin personnel : ne pas le
commiter.

Reconstruire depuis les sources demande du temps de téléchargement et deux
comptes gratuits : **NASA FIRMS** (MAP_KEY, dans `.env`) et **ECMWF** (un seul
Personal Access Token pour le CDS et l'EWDS, licences des jeux de données à
accepter une fois en ligne). EFFIS, GWIS, EDO et BDIFF sont ouverts, sans clé.
La procédure complète, avec le résultat attendu à chaque étape, est dans
[docs/runbooks/materialise-v2.md](docs/runbooks/materialise-v2.md). En bref :

```bash
make dbt-build       # gold/star depuis la silver, avec les tests dbt
make dagster-dev     # interface Dagster sur localhost:3000
```

## Un piège qui a coûté un pays

Natural Earth admin-0 code la France, la Norvège et le Kosovo en
`ISO_A2 = "-99"`. Les trois modules qui attribuent un pays par point-in-polygon
filtraient sur ce champ : **la France était absente de toute la couche climat et
de la table de hotspots**, sur le pays qui a sa propre page. Les totaux
restaient plausibles, rien ne le signalait à l'écran.

Corrigé dans `src/ingest/geo_ref.py`, seul point d'entrée autorisé vers ces
polygones (repli sur `ISO_A2_EH`), et verrouillé par
`test_fireweather_covers_france`.

## Limites connues des données

- EFFIS cartographie au-dessus d'un seuil de détection, qui est passé
  d'environ 20 ha à 1 ha en 2020 : **tous les totaux sont des planchers**, et
  le nombre de petits feux n'est pas comparable avant et après.
- Le FWI et le SPEI sont des moyennes sur tout le territoire d'un pays, pas
  seulement sur la forêt, ce qui tasse l'indice des grands pays.
- Les émissions GFAS voient aussi les feux agricoles et sous le seuil EFFIS :
  elles ne sont **pas divisibles** par la surface brûlée EFFIS.
- La réanalyse FWI est consolidée avec plusieurs mois de retard, donc l'année
  en cours est toujours partielle. Les visuels annuels la neutralisent par la
  mesure `Complete Climate Year`, les modèles ne gardent que les années
  complètes.
- La Russie est exclue de la table d'émissions : 12 % seulement de son
  territoire est dans le domaine d'étude.
- Périodes : périmètres EFFIS depuis 2016, feux déclarés en France (BDIFF)
  depuis 2006, extraction arrêtée fin juillet 2026.

Les limites de chaque modèle sont dans sa carte.

## Attribution

Copernicus Emergency Management Service (EFFIS), Copernicus Climate Change
Service (CDS et EWDS, ERA5, dont la copie publique ARCO-ERA5), Copernicus
European Drought Observatory, Global Wildfire Information System, NASA FIRMS,
Commission européenne (JRC), Open-Meteo (archive historique, CC BY 4.0),
bdiff.agriculture.gouv.fr, geo.api.gouv.fr, Natural Earth, World Bank Open Data.
Réutilisation soumise aux licences respectives, détaillées dans
[docs/sources.md](docs/sources.md).

Les corrélations et les modèles montrés sont descriptifs et n'établissent pas
de causalité.

## Auteur et contact

Tristan Mas. Questions, remarques ou corrections : ouvrez une issue sur ce
dépôt.

Licence du code : MIT, voir [LICENSE](LICENSE). Les jeux de données ingérés ne
sont pas couverts et restent sous leurs licences respectives, voir
[NOTICE](NOTICE).
