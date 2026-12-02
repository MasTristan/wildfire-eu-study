# Escalade : répétition à blanc sur un pseudo-holdout (ce n'est pas un verdict)

Question conditionnelle et rétrospective : parmi les feux cartographiés par EFFIS qui ont atteint 30 ha, en Europe et en Turquie (Ukraine et Russie exclues), avec la météo réanalysée jusqu'au jour J.

**critère atteint, porté par les variables locales tirées du centroïde du périmètre final**

G réuni sur 2022-2023 : 0.0555.

| Bootstrap | Borne basse | Borne haute |
|---|---|---|
| semaine ISO x pays | 0.0397 | 0.0708 |
| semaine ISO (S5) | 0.0445 | 0.0671 |

| Année | G | Borne basse (semaine x pays) |
|---|---|---|
| 2022 | 0.0584 | 0.0365 |
| 2023 | 0.0499 | 0.0251 |

Brier du modèle 0.05933, de B0 0.06739.

| Condition | Tenue |
|---|---|
| 1 | oui |
| 2 | oui |
| 3 | oui |
| 4 | oui |

Formulation B, en lecture, sans effet sur le verdict : atteinte.

G des variantes : NS 0.0245, J-1 0.0590, PP (limite haute rétrospective) 0.0615.

## Données et déroulement

- Aucune colonne absente.
- S4 : demande une extraction complémentaire aux positions VIIRS, non faite.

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
