# Journal des essais exploratoires (protocole, section 12)

Chaque essai est consigné avec sa date. Aucun ne modifie à lui seul le modèle confirmatoire.

## 2026-12-02 : répétition à blanc, développement sur 2018-2023

- Commande : `m08_run.py rehearsal` (apprentissage 2018-2021, pseudo-holdout 2022-2023), données
  figées par `out/data_manifest.csv`. Sorties dans `out/rehearsal/`.
- Contrôles C6 et C7 passés (C7 : compétence de Brier de -0,0072 avec étiquettes permutées).
- Analyses déclarées E1 à E6 calculées dans ce passage ; aucun autre essai, aucune variable, grille
  ni algorithme essayés en dehors du protocole. Aucune donnée de 2024-2025 lue.
- Journalisation MLflow : `m11_mlflow.py` (expérience `escalation-development`).
