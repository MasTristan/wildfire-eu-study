# Journal des essais exploratoires (protocole, section 12)

Chaque essai est consigné avec sa date. Aucun ne modifie à lui seul le modèle confirmatoire.

## 2026-12-02 : répétition à blanc, développement sur 2018-2023

- Commande : `m08_run.py rehearsal` (apprentissage 2018-2021, pseudo-holdout 2022-2023), données
  figées par `out/data_manifest.csv`. Sorties dans `out/rehearsal/`.
- Contrôles C6 et C7 passés (C7 : compétence de Brier de -0,0072 avec étiquettes permutées).
- Analyses déclarées E1 à E6 calculées dans ce passage ; aucun autre essai, aucune variable, grille
  ni algorithme essayés en dehors du protocole. Aucune donnée de 2024-2025 lue.
- Journalisation MLflow : `m11_mlflow.py` (expérience `escalation-development`).

## 2026-12-02 : sensibilité S4 (position VIIRS), phase de développement

- Commandes : `m12_viirs_positions.py`, `m13_viirs_features.py download` puis `features`,
  `m14_viirs_s4.py tune` puis `score`. Espagne, Portugal, Grèce, années de test des plis (2021-2023).
- Modèles des plis réglés sur les trois plis du protocole (centroïdes), mêmes feux scorés au
  centroïde puis à la position VIIRS. Pas de volet sur le holdout ; aucune cible 2024-2025 lue.
- Huit cellules ERA5 supplémentaires demandées au même jeu de données CDS, rangées à part.
