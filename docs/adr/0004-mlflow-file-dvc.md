# 0004. MLflow en store fichier, DVC pour les données, aucun serveur

Statut : proposé le 2026-10-15. Partie MLflow acceptée le 2026-11-09 (store SQLite local, un run par table publiée). Partie DVC en attente : le remote est déclaré mais aucun stockage n'est encore configuré, les données ne sont donc pas poussées. Exception décidée le 2026-11-10 : les sorties de modèles (`data/lake/gold/model_out`, moins de 300 Ko) sont versionnées dans git, pour que les cartes de modèle se vérifient sur un clone neuf et en CI ; le schéma en étoile (5 Mo) est publié en asset de la release `v2.0` et se télécharge par `scripts/fetch_release_data.py`. Partie DVC abandonnée le 2026-12-01 (voir l'amendement en fin de document).

## Contexte

Un seul poste, une seule personne, zéro budget cloud (règle du projet),
mais chaque figure de la publication doit remonter à un run et à une
version de données identifiables.

## Décision

- MLflow en store local sans serveur (`mlruns/`, gitignoré) : métadonnées
  dans un fichier SQLite, artefacts dans un dossier. Le store « fichiers
  plats » de MLflow est en maintenance depuis la version 3, SQLite est le
  store local recommandé ; `mlflow ui` le lit directement.
- Cartes de modèle en Markdown versionnées dans le dépôt, qui citent
  l'identifiant de run.
- DVC pour versionner gold, feature store et sorties de modèles, avec un
  remote S3 gratuit (Cloudflare R2 ou Backblaze B2, quota vérifié le jour
  de la décision). La bronze n'est pas versionnée : re-téléchargeable.
- Publication des données et des modèles sur Hugging Face, release finale
  figée avec DOI sur Zenodo.

## Alternatives écartées

- Serveur MLflow ou Docker Compose : aucun second lecteur, donc aucun
  bénéfice ; introduit en fin de parcours seulement s'il reste du temps.
- Weights and Biases : service tiers, et le projet ne dépend d'aucune
  licence ni compte payant.

## Note du 2026-11-09

DVC ne fait plus partie de l'environnement du projet : il s'exécute comme
outil isolé (`uvx --from "dvc[s3]==3.67.1" dvc`, cible `make dvc-status`).
Sa dépendance `hydra-core` verrouillait `antlr4` en 4.9, ce qui faisait
planter la sélection d'assets de Dagster 1.13. Le code du projet n'importe
pas DVC, et la décision ci-dessus est inchangée.

## Amendement du 2026-12-01 : DVC abandonné

Aucune donnée n'a été suivie par DVC : le dépôt ne contient aucun fichier
`.dvc` de suivi et aucun stockage distant n'a été configuré. La partie DVC de
la décision est retirée, avec le dossier `.dvc/`, le fichier `.dvcignore` et
la cible `make dvc-status`.

La reproductibilité des données repose désormais sur :

- les scripts d'extraction et de transformation versionnés (`src/ingest/`,
  `src/transform/`, `dbt/`) ;
- les points d'accès et jeux de données déclarés dans le code
  (`src/config.py`, `src/ingest/`) et le catalogue (`docs/sources.md`), les
  instantanés de référence de `src/transform/reference/` et les versions
  verrouillées dans `uv.lock` ;
- les sorties de modèles versionnées dans git, le schéma en étoile publié avec
  la release `v2.0` et la référence de parité de la v1, contrôlée par
  empreinte SHA-256.

Limite : les données brutes ne sont pas figées. Un producteur peut réviser une
source en ligne, et une reconstruction ultérieure peut alors différer des
tables publiées.

La partie MLflow est inchangée : store local sans serveur dans `mlruns/`,
métadonnées SQLite et artefacts dans un dossier.
