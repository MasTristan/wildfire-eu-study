# Escalade : verdict du passage unique

Question conditionnelle et rétrospective : parmi les feux cartographiés par EFFIS qui ont atteint 30 ha, en Europe et en Turquie (Ukraine et Russie exclues), avec la météo réanalysée jusqu'au jour J.

**critère non atteint (conditions manquées : 1, 3) : gain positif sous la barre**

G réuni sur 2024-2025 : 0.0246.

| Bootstrap | Borne basse | Borne haute |
|---|---|---|
| semaine ISO x pays | 0.0106 | 0.0383 |
| semaine ISO (S5) | 0.0065 | 0.0400 |

| Année | G | Borne basse (semaine x pays) |
|---|---|---|
| 2024 | 0.0076 | -0.0135 |
| 2025 | 0.0362 | 0.0182 |

Brier du modèle 0.07079, de B0 0.07981.

| Condition | Tenue |
|---|---|
| 1 | non |
| 2 | oui |
| 3 | non |
| 4 | oui |

Formulation B, en lecture, sans effet sur le verdict : non atteinte.

G des variantes : NS -0.0201, J-1 0.0241, PP (limite haute rétrospective) 0.0275.

## Données et déroulement

- Aucune colonne absente.
- `lc_broadleaf` manque sur 15.8% des feux évalués contre 10.3% des années d'ajustement.
- `lc_conifer` manque sur 15.8% des feux évalués contre 10.3% des années d'ajustement.
- `lc_mixed` manque sur 15.8% des feux évalués contre 10.3% des années d'ajustement.
- `lc_shrub_sclero` manque sur 15.8% des feux évalués contre 10.3% des années d'ajustement.
- `lc_transitional` manque sur 15.8% des feux évalués contre 10.3% des années d'ajustement.
- `lc_grass` manque sur 15.8% des feux évalués contre 10.3% des années d'ajustement.
- `lc_agri` manque sur 15.8% des feux évalués contre 10.3% des années d'ajustement.
- `lc_artificial` manque sur 15.8% des feux évalués contre 10.3% des années d'ajustement.
- S4 : faite en développement (plis 2021-2023, ES, PT, GR), voir out/s4_results.csv ; pas de volet sur le holdout.

## Limites

- résultat conditionnel à l'atteinte de 30 ha
- rétrospectif : réanalyse, météo et FWI du jour J supposés connus
- position et variables locales tirées du centroïde du périmètre final
- `FIREDATE` incertaine (première détection le lendemain dans 10,5 % des cas contrôlés, sur 2019-2023 ; 2018 non contrôlé)
- occupation du sol manquante en Turquie (10,3 % des feux de 2018-2023, 15,8 % de 2024-2025, avec 1 feu moldave)
- maturité inégale des étiquettes (périmètres 2016-2021 retraités en bloc plus tard, 2024-2025 récents)
- effort de cartographie variable par pays et par an
- Ukraine, Russie, Afrique du Nord et Levant hors champ
- deux années de test
- feux groupés dans le temps et l'espace
- millésimes statiques estimés après coup par leurs producteurs
