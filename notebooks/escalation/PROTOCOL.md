# Escalade : protocole pré-enregistré (écrit avant le premier entraînement)

Question : au départ d'un feu, avec ce qu'on sait le jour J, peut-on dire s'il deviendra grand,
mieux que les références simples ?

Écrit le 2026-11-30, à partir des comptages de [FEASIBILITY.md](FEASIBILITY.md). Aucun modèle n'a
été entraîné et aucun lien entre variable explicative et cible n'a été mesuré. Version en vigueur :
amendement 2 du 2026-11-30 (section 16).

## 0. Statut

**Aucun point ouvert.** La formulation A du critère est retenue (section 8), décision par délégation du
propriétaire. On appelle **premier entraînement** le premier ajustement d'un modèle (références comprises) ou le premier croisement d'une
variable avec la cible. Il n'a lieu qu'après les contrôles consignés de la section 2.

Après le premier entraînement, ne changent plus : la question, la population, la cible, le découpage,
les références et leur définition, les métriques, les intervalles, la formulation du critère et ses
seuils, la rédaction du verdict et ses mentions obligatoires, la procédure du passage unique. Le reste
ne change que par amendement daté (section 12).

## 1. Question et énoncé du résultat

La question est **conditionnelle** et **rétrospective** :

> Parmi les feux cartographiés par EFFIS qui ont atteint 30 ha, en Europe et en Turquie (Ukraine et
> Russie exclues), un modèle qui voit la météo réanalysée jusqu'au jour J, l'indice FWI, la
> sécheresse et les abords du point prédit-il mieux ceux qui atteindront 500 ha que la meilleure de
> trois références : « FWI du jour J, mois et pays » (B2), « climatologie du lieu » (B3) et « FWI,
> mois, pays et climatologie du lieu réunis » (B4) ?

Tout énoncé du résultat reprend ces deux restrictions, et les mentions obligatoires de la section 8
quand elles s'appliquent. La sélection à 30 ha utilise la surface finale ; la réanalyse ERA5 n'est pas
disponible le jour même.

## 2. Population, cible, découpage

- Source : périmètres EFFIS, tels que chargés par `common.load_perimeters` ; identifiant `id`.
- Clé de jointure de toutes les tables de variables : `fire_id`, égale au `fire_event_key` de
  `fact_fireevent`, soit `"EFFIS_" + id` du périmètre. Le code d'assemblage vérifie la bijection entre
  ces clés et la population de 21 909 feux, et échoue sinon.
- Population (`common.population`) : surface finale de 30 ha ou plus, pays des cinq groupes
  européens de `common.py` (`EUROPE_GROUPS`, 38 pays), `FIREDATE` en 2018-2025. Tous les mois.
- Cible principale : surface finale (`AREA_HA`) de **500 ha ou plus**. Sensibilité : 1 000 ha ou plus.

| Rôle | Années | Feux | Positifs 500 ha | Positifs 1 000 ha |
|---|---|---|---|---|
| Apprentissage | 2018-2021 | 9 440 | 681 | 301 |
| Validation | 2022-2023 | 5 656 | 411 | 202 |
| **Holdout gelé** | **2024-2025** | **6 813** | **594** | **310** |

Soit 21 909 feux. Les années 2016, 2017 et 2026 ne servent à rien dans cette question.

Gel des données : avant le premier entraînement, les empreintes SHA-256 de la table des périmètres et
des fichiers de variables, avec leurs effectifs et la date de l'instantané des périmètres, sont écrites
dans `out/data_manifest.csv`. Ces fichiers ne changent plus ensuite, sauf amendement. Les effectifs du
tableau doivent être retrouvés exactement.

**Contrôles consignés avant le premier entraînement**, dans `out/pretraining_checks.md`, commité.
Aucun ne touche la cible.

1. Date de J : sur 2019-2023 (Espagne, Portugal, Grèce), écart entre `FIREDATE` et la première
   détection VIIRS en jour UTC, à partir des sorties de FEASIBILITY.md
   (`out/f03_viirs_date_offset.csv`), avec le fuseau supposé de `FIREDATE`. EFFIS ne documente pas ce
   fuseau ; la sortie existante compare la date de `FIREDATE`, prise telle quelle, à la date
   d'acquisition VIIRS (UTC). Limite : 2018 n'est pas couvert par ces sorties, la date de J n'y est pas
   contrôlée.
2. Pays : nombre de feux dont le pays Natural Earth (section 3) diffère du code EFFIS.
3. Part de manquants par colonne sur 2018-2023 (section 4).

## 3. Variables

Fournies par les extractions météo et statiques. J est la date de `FIREDATE`, sans l'heure. Les
valeurs journalières sont des journées UTC. Toutes les colonnes journalières entrent telles quelles
(une colonne par variable et par jour) : **aucune variable dérivée, aucune sélection de variables**.

### Analyse principale : 80 colonnes

| Famille | Variables | Jours | Colonnes |
|---|---|---|---|
| Météo ERA5 du jour J | `tmax`, `tmean`, `rh_min`, `wind10_mean`, `wind10_max`, `gust_max`, `precip_sum` | J | 7 |
| Météo ERA5 antérieure | les mêmes 7 | J-7 à J-1 | 49 |
| FWI | FWI journalier local | J-7 à J | 8 |
| Sécheresse | SPEI-3 de la dernière décade close avant J (fin strictement antérieure à J) | | 1 |
| Relief (disque de 5 km) | `elev_mean`, `elev_std`, `slope_mean` | | 3 |
| Occupation du sol (disque de 5 km) | `lc_broadleaf`, `lc_conifer`, `lc_mixed`, `lc_shrub_sclero`, `lc_transitional`, `lc_grass`, `lc_agri`, `lc_artificial`, millésime strictement antérieur à l'année du feu | | 8 |
| Population et routes (disque de 5 km) | `pop_sum`, `road_density` | | 2 |
| Mois | mois de J, entier de 1 à 12 | | 1 |
| Pays | catégorielle, 38 codes dans l'ordre alphabétique | | 1 |

Les **13 colonnes statiques** sont celles du relief (3), de l'occupation du sol (8), de la population
et des routes (2). `lc_other`, colonne de bouclage des parts d'occupation du sol, n'entre jamais dans un
modèle : les 8 colonnes `lc_*` du tableau sont les seules. L'occupation du sol vient des couches CORINE
2012 et 2018 redistribuées (Zenodo 12696960), qui ne couvrent pas la Turquie (section 4).

- Le disque est centré sur le centroïde du périmètre final, faute de position de départ.
- `pays` : pays Natural Earth contenant le centroïde (`src/ingest/geo_ref.py`) ; si le point n'est
  dans aucun des 38 pays, le polygone le plus proche parmi eux (distance en EPSG:3035). Le code
  EFFIS (`country_key`) définit la population, les groupes de pays, les blocs du bootstrap et les
  résultats par pays, et sert au comptage de la section 2. Il n'est jamais une variable.
- `pop_sum` : époque de population non postérieure à l'année du feu. Relief et routes sont des
  couches fixes, dont la date de la source est notée dans le manifeste.
- Une même source et un même calcul pour toutes les années. Deux sources météo mêlées exigent un
  amendement et un contrôle d'identité sur un échantillon commun avant le premier entraînement.

### Variantes (elles ne décident pas du critère)

| Nom | Contenu | Colonnes | Références de comparaison |
|---|---|---|---|
| **J-1** | météo et FWI de J-7 à J-1 seulement ; le reste inchangé | 72 | B1, B2 et B4 avec le FWI de J-1 à la place de J (B1-J-1, B2-J-1, B4-J-1) ; B3 inchangée |
| **NS**, sans statique | les 80 colonnes moins les 13 colonnes statiques | 67 | B1, B2, B3, B4 de l'analyse principale |
| **PP**, prévision parfaite | les 80 colonnes plus météo et FWI de J+1 et J+2 | 96 | B1, B2, B3, B4 de l'analyse principale ; en plus, en lecture, B2-PP et B4-PP (FWI de J, J+1 et J+2 à la place du FWI de J) |

Le G d'une variante est calculé contre ses références B2, B3 et B4 : celles de J-1 (B2-J-1, B3,
B4-J-1) pour J-1, celles de l'analyse principale pour NS et PP. Chaque variante est réglée et évaluée
sur le holdout. J-1 et NS commandent les mentions obligatoires de la section 8.

PP utilise des données postérieures au départ. C'est une **limite haute rétrospective**, déclarée
comme telle partout où elle est citée. Elle n'est jamais appelée prédiction et ne peut pas faire
atteindre le critère.

## 4. Variables manquantes (règles écrites avant la livraison)

Variables **obligatoires** : FWI de J-7 à J, `tmax`, `rh_min`, `wind10_mean` et `precip_sum` de J-7
à J, mois, pays.

| Cas | Règle |
|---|---|
| Variable obligatoire absente de la livraison | Aucun entraînement. Compléter l'extraction, ou amendement daté avant le premier entraînement. |
| Autre variable absente (`tmean`, `wind10_max`, `gust_max`, SPEI-3, relief, occupation du sol, population, routes) | Le modèle complet est entraîné sans elle, sans substitut. Un substitut n'entre que par amendement daté avant le premier entraînement. La liste des absences figure dans le verdict ; le critère ne change pas. |
| Colonne manquante sur plus de 20 % des feux de 2018-2023 | Traitée comme absente (compté avant le premier entraînement). Variable obligatoire dans ce cas : aucun entraînement. |
| Valeur manquante isolée | Pas d'imputation, aucun feu retiré : LightGBM traite les manquants. |
| FWI manquant au point de grille le plus proche | Point valide le plus proche à la même date, pour tous les jours. S'il reste un trou : LightGBM le traite ; B1 prend la médiane de la colonne sur ses années d'ajustement. |
| Feu de la population absent d'un fichier livré | Compléter l'extraction : la jointure couvre les 21 909 feux, aucun n'est retiré. |
| Couverture du holdout | Avant le passage, seuls les manquants de 2024-2025 sont comptés. Si une colonne dépasse de plus de 5 points sa part de manquants de 2018-2023, l'extraction est corrigée avant le passage ; si c'est impossible, le passage a lieu avec les manquants et le verdict le dit. |
| J+1 ou J+2 absents | La variante PP n'est pas faite, et c'est écrit. |

**Cas constaté avant tout entraînement : occupation du sol en Turquie.** La source ne couvre pas la
Turquie. Les 8 parts `lc_*` manquent pour 10,3 % des feux de 2018-2023 et 15,8 % de ceux de 2024-2025
(2 627 feux turcs et 1 moldave), soit un écart de 5,5 points, au-delà de la tolérance de 5 points. La
règle « si c'est impossible, le passage a lieu avec les manquants et le verdict le dit » s'applique,
sauf si des rasters CORINE officiels couvrant la Turquie sont livrés avant le premier entraînement
(amendement 3). Après le premier entraînement, cette couverture n'est plus corrigée. Les parts restent
dans le modèle (moins de 20 % de manquants sur 2018-2023). Sensibilité S6 (section 10).

## 5. Modèle complet et réglage

LightGBM 4.6.0 (version épinglée), classification binaire.

- Fixés : `objective=binary`, `learning_rate=0.02`, `bagging_fraction=0.8`, `bagging_freq=1`,
  `min_data_per_group=50`, `cat_smooth=10`, `deterministic=true`, `force_row_wise=true`,
  `num_threads=6` ; `pays` déclarée catégorielle ; les autres paramètres à leur défaut. Aucune
  pondération des classes, aucun rééchantillonnage, aucune recalibration des prédictions qui servent au
  critère (la lecture recalée de la section 7 est à part).
- Grille (24 combinaisons) :

| Paramètre | Valeurs |
|---|---|
| `num_leaves` | 7, 15, 31 |
| `min_data_in_leaf` | 50, 200 |
| `lambda_l2` | 1, 10 |
| `feature_fraction` | 0,7 ; 1,0 |

- **Plis glissants** : apprentissage 2018-2020, test 2021 ; 2018-2021, test 2022 ; 2018-2022, test
  2023 (219, 270 et 141 positifs).
- **Choix** : pour chaque combinaison, 3 000 itérations par pli (graine 42), sans arrêt anticipé par
  pli. On retient le couple (combinaison, nombre d'itérations) qui minimise la log-loss moyenne sur
  les 8 302 lignes de test réunies des trois plis. Égalité : le moins d'itérations, puis le plus petit
  `num_leaves`, le plus grand `min_data_in_leaf`, le plus grand `lambda_l2`, la plus petite
  `feature_fraction`. Un nombre d'itérations retenu égal à 3 000 est consigné comme borne atteinte ; la
  procédure ne change pas.
- **Réajustement** sur 2018-2023 (15 096 feux, 1 092 positifs) avec ce couple, sans ajuster le nombre
  d'itérations à la taille.
- **Graines** : la prédiction est la moyenne des probabilités de 10 modèles, graines 0 à 9
  (paramètre `seed`). Réglage en graine 42.
- **Mêmes paramètres fixes, même grille, même budget, mêmes plis, mêmes graines pour B2, B4, B5**,
  leurs versions J-1 et PP quand elles existent (section 6) et chaque variante. Chacun est réglé à
  nouveau par la même procédure. R et m de B3 sont choisis avant le réglage de B4.

Les scores de 2022-2023 servent au réglage et à l'exploration : ils sont optimistes et ne sont jamais
présentés comme un test.

## 6. Références

| Nom | Définition exacte | Rôle |
|---|---|---|
| B0 | Part des feux de 500 ha ou plus sur les années d'ajustement, constante (pour le holdout : 1 092 / 15 096). Zéro de la compétence de Brier. | condition 4 |
| B1 | Régression logistique sans pénalité (`scikit-learn` 1.9.1, `penalty=None`) sur `log(1 + FWI de J)`. En complément, taux d'ajustement par classe de danger EFFIS (bornes 5,2 ; 11,2 ; 21,3 ; 38 ; 50). | lecture |
| B2 | LightGBM sur FWI de J, mois, pays (section 5). | critère |
| B3 | Climatologie du lieu, formule ci-dessous. | critère |
| B4 | LightGBM sur FWI de J, mois, pays et score B3 (calculé hors année du feu, avec les mêmes R et m que B3). Versions J-1 (FWI de J-1) et PP (FWI de J, J+1, J+2), comme B2. | critère |
| B5 | Le modèle complet sans `pays` ni les 13 colonnes statiques : météo, FWI, SPEI-3 et mois seulement (66 colonnes), même procédure. | lecture, jamais décisive |

**B3.** Soit un feu à scorer, d'année a et de pays c. E contient les feux de la population des seules
années d'apprentissage, moins l'année a :

- pendant le réglage, les années d'apprentissage du pli, moins l'année scorée ;
- au holdout, E = 2018-2023, pour 2024 comme pour 2025 : les étiquettes de 2024 ne servent jamais à
  scorer 2025 ;
- pour une ligne d'ajustement (score B3 donné à B4), les années d'ajustement moins a.

Sur E : p_g la part globale de grands feux ; N_c et K_c le nombre de feux et de grands feux du pays c,
d'où p_c = (K_c + 50 p_g) / (N_c + 50) ; n et k le nombre de feux et de grands feux dont le centroïde
est à R km ou moins (distance haversine, rayon terrestre 6 371 km). La prédiction est
**(k + m p_c) / (n + m)**. R (25, 50 ou 100 km) et m (10, 30 ou 100) sont choisis par la log-loss
moyenne des mêmes plis. `pays` est la variable de la section 3.

## 7. Métriques et intervalles

Calculées sur le holdout réuni (2024-2025), puis sur 2024 et 2025.

- **Gain** (quantité du critère) : G = 1 - BS_modèle / min(BS_B2, BS_B3, BS_B4), où BS est le score de
  Brier. La meilleure des trois est celle dont le BS est le plus bas **sur l'ensemble évalué** ; le
  minimum est recalculé sur chaque réplicat du bootstrap. Elle n'est pas désignée à l'avance, le modèle
  doit battre les trois.
- Compétence de Brier de chaque modèle : 1 - BS / BS_B0.
- PR-AUC (`average_precision_score`) de chaque modèle, et son écart à la plus haute de B2, B3 et B4.
- Lecture contre B5 : 1 - BS_modèle / BS_B5, avec son intervalle.
- Fiabilité : 10 classes d'effectif égal par probabilité prédite, probabilité moyenne contre fréquence
  observée ; rapport entre positifs observés et prédits.
- **Intervalles** : deux bootstraps par blocs, 10 000 réplicats chacun, chacun avec
  `numpy.random.default_rng(42)`, tirage avec remise des blocs de l'ensemble évalué, mêmes tirages pour
  tous les modèles, intervalle à 95 % par percentiles (2,5 et 97,5).
  - Principal : blocs semaine ISO x pays EFFIS (902 blocs sur le holdout). Il sert à tous les
    intervalles de ce document.
  - S5 : blocs semaine ISO seule, tous pays réunis. Il donne un second intervalle de G, dont la borne
    basse entre dans la condition 2.

  Les modèles ne sont pas réajustés dans le bootstrap : la variance d'apprentissage n'y est pas, la
  moyenne de 10 graines n'en réduit que la part due aux graines.

**Calibration, en lecture, sans effet sur le verdict**, sur le holdout réuni :

- décomposition du Brier (fiabilité, résolution, incertitude) du modèle, de B2, B3 et B4, sur les
  10 classes ci-dessus, avec le résidu dû au regroupement en classes ;
- G après recalage d'intercept sur le holdout : pour le modèle et pour chacune de B2, B3 et B4, une
  régression logistique sur le logit prédit, intercept seul (pente fixée à 1) ; G est recalculé sur ces
  prédictions recalées ;
- si G brut ≥ 0,05 et G recalé < 0,02, le dire.

## 8. Critère de décision

**Formulation retenue : A**, condition 3 à 0,02 comprise : décision par délégation du propriétaire,
comme les autres décisions de l'amendement 1. Comparaisons sur les valeurs non arrondies. « Borne basse » : percentile
2,5 de G ; « borne haute » : percentile 97,5.

### Formulation A (retenue) : effet réuni, reproduit chaque année

Le critère est atteint si les quatre conditions tiennent :

1. G sur 2024-2025 réunies **≥ 0,05** (5 % de score de Brier en moins) ;
2. la plus basse des deux bornes basses de G sur 2024-2025 réunies (bootstrap principal et S5)
   **> 0** ;
3. G **≥ 0,02** sur 2024 et sur 2025, chacune séparément ;
4. BS_modèle < BS_B0 sur 2024-2025 réunies.

### Formulation B (en lecture) : effet reproduit chaque année

Sur 2024 et sur 2025 chacune : G ≥ 0,03 ; borne basse de G de l'année (bootstrap principal) > 0 ;
BS_modèle < BS_B0. Elle est calculée et rapportée, sans effet sur le verdict.

### Mentions obligatoires

Quand le critère est atteint en analyse principale, le verdict porte les mentions dont la condition
tient. G(NS) et G(J-1) sont les valeurs du G de ces variantes sur le holdout réuni (section 3).

| Condition | Mention |
|---|---|
| G(NS) < 0,05 | « porté par les variables locales tirées du centroïde du périmètre final » |
| G(J-1) < 0,05 | « non confirmé sans la météo du jour J » |

### Rédaction du verdict

- Les quatre conditions tiennent : **« critère atteint »**, suivi des mentions obligatoires.
- Sinon : **« critère non atteint »**, les conditions manquées étant citées, suivi de la première
  modalité qui s'applique :
  1. la condition 1 tient et la condition 3 échoue : « gain non reproduit sur les deux années » ;
  2. la condition 2 échoue : « pas de gain démontré » ;
  3. la condition 1 échoue : « gain positif sous la barre » ;
  4. seule la condition 4 échoue : aucune modalité.
- « Pas de gain démontré » n'est jamais écrit « pas de gain ».
- Dans tous les cas, G réuni est rapporté avec sa borne basse et sa borne haute, pour les deux
  bootstraps, et la phrase de calibration de la section 7 est ajoutée si sa condition tient.
- Pas d'autre qualificatif.

### Précision attendue

Calcul sur une population **synthétique** (annexe), avec pour seules entrées les comptages du holdout
(6 813 feux, 594 positifs) : la référence, qui tient lieu de la meilleure de B2, B3 et B4, voit une
partie du signal, le modèle tout le signal. Deux niveaux supposés de compétence de cette référence
(0,03 et 0,08). L'effet de grappe est encadré par un facteur de variance de 1 (positifs indépendants)
à 2,5 (594 / 235 blocs positifs, FEASIBILITY.md section 7). Chaque cellule donne l'étendue sur ces
deux facteurs. A et B : probabilité d'atteindre le critère.

| Compétence de la référence | Gain vrai G | Compétence du modèle | Demi-largeur 95 %, réuni | Demi-largeur 95 %, une année | A | B |
|---|---|---|---|---|---|---|
| 0,03 | 0,03 | 0,059 | 0,011 à 0,017 | 0,015 à 0,024 | 0,00 à 0,01 | 0,25 |
| 0,03 | 0,05 | 0,078 | 0,014 à 0,023 | 0,020 à 0,032 | 0,50 | 0,75 à 0,95 |
| 0,03 | 0,07 | 0,098 | 0,017 à 0,027 | 0,024 à 0,039 | 0,92 à 0,99 | 0,89 à 1,00 |
| 0,03 | 0,10 | 0,127 | 0,021 à 0,033 | 0,030 à 0,047 | 1,00 | 0,98 à 1,00 |
| 0,08 | 0,03 | 0,108 | 0,012 à 0,019 | 0,017 à 0,027 | 0,00 à 0,02 | 0,25 |
| 0,08 | 0,05 | 0,126 | 0,015 à 0,024 | 0,022 à 0,035 | 0,50 | 0,66 à 0,93 |
| 0,08 | 0,07 | 0,144 | 0,018 à 0,029 | 0,026 à 0,041 | 0,91 à 0,98 | 0,84 à 1,00 |
| 0,08 | 0,10 | 0,172 | 0,022 à 0,035 | 0,031 à 0,049 | 1,00 | 0,96 à 1,00 |

Lecture :

- **Atteignable en principe** : un gain G demande une compétence du modèle de
  1 - (1 - G)(1 - compétence de la référence), soit 0,08 à 0,13 pour G = 0,05. Rien ne l'interdit ;
  que les données portent ce signal est précisément la question. Sur ce holdout (BS_B0 voisin de
  0,080), G = 0,05 vaut environ 0,004 de Brier.
- **Décelable** : un gain vrai de 0,05 sort de zéro dans tous les cas du tableau. En A, la condition 1
  est celle qui mord : un gain vrai égal au seuil passe une fois sur deux, un gain de 0,07 au moins
  neuf fois sur dix.
- Le tableau suppose le même gain les deux années, ne modélise pas les blocs de S5 et ignore la
  variance d'apprentissage et les écarts de taux de base entre années : ces probabilités sont des ordres
  de grandeur, plutôt favorables. La condition 3 n'y change presque rien parce que les deux années y ont
  le même gain vrai.

### Pourquoi A

A demande un effet utile (5 %) mesuré avec toute la précision des 594 positifs, et la condition 3
empêche qu'une seule année porte le résultat. B accepte un effet plus petit (3 %) mais fait décider
deux échantillons deux fois plus petits, dont les taux de base diffèrent (7,5 % en 2024, 9,8 % en
2025) : l'échec peut venir d'une seule année par manque de précision. Le seuil de 5 % est face à trois
références qui connaissent le FWI, le mois, le pays ou le lieu : il n'est pas comparable aux 10 % du
spike Q1, atteints ou manqués face à un modèle de compétence presque nulle.

## 9. Passage unique sur le holdout

1. Préalables, tous commités et poussés : amendement 1 ; manifeste des données et contrôles consignés
   de la section 2 ; code complet ; contrôles de la section 13 verts ; `EXPLORATORY.md` à jour ;
   répétition à blanc du programme entier avec 2022-2023 en pseudo-holdout (apprentissage 2018-2021).
   Les contrôles qui touchent la cible ou les prédictions de 2024-2025 (positifs de C4, C6) s'exécutent
   pendant le passage, avant tout calcul de métrique ; avant lui, ils sont éprouvés sur le
   pseudo-holdout.
2. Les fichiers de développement ne contiennent la cible que pour 2018-2023. La cible de 2024-2025
   n'est lue que par le programme de passage, sur option explicite.
3. **Une seule commande**, depuis un arbre git propre, sur un commit poussé. Elle refuse de démarrer si
   `out/holdout/` existe. Elle réajuste, prédit et calcule en une fois l'analyse principale, les
   références B0 à B5, les variantes J-1, NS et PP, les sensibilités, le recalage de lecture et les
   analyses déclarées qui portent sur le holdout. Les métriques ne sont affichées et écrites qu'à la
   fin.
4. Le passage a lieu quels que soient les résultats de validation.
5. Arrêt avant qu'une métrique du holdout ait été écrite ou affichée : correction permise, consignée
   dans le verdict, puis relance.
6. Défaut découvert après : aucune correction ne remplace le verdict. Si une fuite ou une erreur de
   calcul est établie, le verdict devient **« invalide »** (ni atteint ni non atteint) ; le calcul
   corrigé peut être publié, avec l'original, comme exploratoire. Tout autre choix regretté
   (variables, réglage, seuil) ne rouvre rien.
7. Les sorties et le verdict sont commités tels quels, quel que soit le résultat.

## 10. Sensibilités déclarées

Toutes rapportées avec G et son intervalle ; aucune ne remplace le verdict. Trois entrent dans sa
rédaction, selon la section 8 : la borne basse de S5 (condition 2), J-1 et NS (mentions obligatoires).
Les autres ne le changent pas.

| Nom | Contenu |
|---|---|
| J-1 | variante de la section 3 |
| NS | variante de la section 3 (sans les 13 colonnes statiques) |
| PP | variante de la section 3 (limite haute rétrospective) |
| S1, 1 000 ha | cible à 1 000 ha ; modèle et B1 à B5 réglés et réajustés sur cette cible (B4 avec les R et m de B3 sur cette cible) |
| S2, juin à septembre | prédictions de l'analyse principale, métriques sur les seuls feux de juin à septembre ; B0 = taux de juin à septembre des années d'ajustement |
| S3, feux isolés | mêmes prédictions, sur les feux sans autre feu de la population à 10 km (puis 25 km) dont la date est entre J-7 et J ; B0 = taux des feux isolés des années d'ajustement. Le voisinage sert à choisir le sous-ensemble, jamais de variable |
| S4, position VIIRS | Espagne, Portugal, Grèce, feux des années de test des plis (2021-2023) ayant une détection VIIRS S-NPP à moins de 500 m du périmètre et à 5 jours près ; position = moyenne des détections du premier jour détecté. Les modèles des plis, ajustés sur les centroïdes, scorent les mêmes feux avec les variables au centroïde puis à la position VIIRS (`pays` et score B3 recalculés à la position évaluée). Demande une extraction complémentaire : si elle n'est pas faite, c'est écrit. Pas de volet sur le holdout (VIIRS local jusqu'en 2023) |
| S5, blocs larges | intervalles de G refaits avec pour bloc la semaine ISO, tous pays réunis (section 7) |
| S6, sans la Turquie | métriques de l'analyse principale sans les feux de Turquie (code EFFIS `TR`), mêmes prédictions ; B0 recalculé sans la Turquie sur les années d'ajustement. Rapportée, jamais décisive |

## 11. Ce qui reste intéressant si le critère échoue (exploratoire)

Analyses déclarées ici, rapportées quel que soit le verdict, toujours étiquetées « exploratoire ». Une
différence n'est dite **observée** que si son intervalle à 95 % (bootstrap par blocs) exclut zéro ;
sinon elle est rapportée comme non établie ; E5 a sa propre formule. Aucune correction pour
comparaisons multiples, aucune lecture causale, aucune ne rouvre le critère. Pour E2, E3 et E4, les
formulations « part de la performance due à X » et « la météo explique » sont interdites. « Plis 2022
et 2023 » : modèles ajustés sur les seules années antérieures, réglages retenus, 10 graines.

| N° | Analyse | Mesure | Données |
|---|---|---|---|
| E1 | La question posée : mieux que le FWI seul ? | G du modèle complet contre B1, et de B2 contre B1 | holdout |
| E2 | Écart de compétence entre jeux de colonnes réglés chacun par la même procédure | compétence de Brier de PP moins celle de l'analyse principale, en points ; même écart entre B2-PP et B2, et entre B4-PP et B4 | plis 2022 et 2023, puis holdout |
| E3 | Quelles familles de variables comptent | importance par **permutation groupée** : les colonnes d'une famille de la section 3 permutées ensemble à l'intérieur de chaque croisement année x groupe de pays (les cinq groupes de `common.py`), 20 permutations (graine 42), hausse relative du Brier. Famille observée : intervalle sur 2022-2023 réunies excluant zéro (perte par feu moyennée sur les permutations) et même signe chaque année. SHAP n'est pas utilisé | plis 2022 et 2023 (validation) |
| E4 | Contrôle d'E3, car les colonnes sont corrélées | ablation : chaque famille retirée, réajustement avec les hyperparamètres du modèle complet, écart de Brier | plis 2022 et 2023 |
| E5 | Par pays | G et compétence de Brier pour les pays avec 10 positifs ou plus sur le holdout. Un intervalle excluant zéro se dit « écart non nul sans correction pour comparaisons multiples » | holdout |
| E6 | Lecture opérationnelle | part des grands feux parmi les 10 % de feux au risque prédit le plus haut, et précision de ce décile, pour le modèle, B2, B3 et B4 | holdout |

Pour E2 : PP suppose la météo de J+1 et J+2 parfaitement connue, et beaucoup de feux sont finis le jour
même (82 % en 2023 ont `FINALDATE` égale à `FIREDATE`, FEASIBILITY.md section 3). L'écart dit ce que la
compétence gagne quand ces colonnes sont ajoutées, sans lecture causale. Aucun feu n'est filtré sur sa
durée.

## 12. Exploration et amendements

**Permis**, sur 2018-2023 seulement et après les contrôles consignés de la section 2 : contrôles de
qualité, distributions, croisements avec la cible, importances, essais d'autres variables, grilles ou
algorithmes. Chaque essai est consigné avec sa date dans `EXPLORATORY.md`. Aucun ne modifie à lui seul
le modèle confirmatoire.

**Permis sur 2024-2025 avant le passage** : compter les feux, vérifier la jointure, compter les
manquants par colonne et les écarts de pays de la section 2. Rien d'autre.

**Interdit** : lire la cible de 2024-2025 hors du programme de passage ; regarder une distribution de
variable de 2024-2025 ; ajuster un modèle ou une référence avec une ligne de 2024-2025 (seule
exception : le recalage d'intercept de lecture de la section 7, dans le programme de passage) ; utiliser
2026 ; utiliser une variable de feux récents ou voisins, en exploration comme par amendement.

**Amendements** : tout changement après le premier commit de ce document est un amendement daté, motivé,
ajouté à la section 16, commité et poussé **avant** le passage. Les sections concernées sont réécrites,
la section 16 dit ce qu'elles disaient, et le texte antérieur reste dans l'historique git. Avant le
premier entraînement, un amendement peut porter sur tout. Après, il peut porter sur les variables du
modèle complet, la grille, la source ou la correction d'une extraction (sauf la couverture de
l'occupation du sol en Turquie, section 4), jamais sur la liste de la section 0. Une nouvelle grille vaut aussi pour B2, B4 et B5. Après l'ouverture du holdout, aucun
amendement.

## 13. Fuites interdites et contrôles

| Interdit | Raison |
|---|---|
| `AREA_HA`, `area_ha` | cible et filtre |
| `FINALDATE`, `LASTUPDATE` | connus après le feu |
| `CLASS`, `ba_class` | état de consolidation du périmètre |
| Parts d'occupation du sol d'EFFIS (`BROADLEA` à `OTHERLC`), `landcover_dominant_key` | calculées dans le périmètre final |
| `PERCNA2K`, `pct_natura2000` | calculées dans le périmètre final |
| `geometry`, `centroid_lat`, `centroid_lon`, comme variables | forme finale (le centroïde ne sert que de position) |
| `COUNTRY`, `country_key` comme variable | attribués depuis le périmètre : remplacés par `pays` |
| Heure de `FIREDATE` | suit la détection ou la cartographie |
| `PROVINCE`, `COMMUNE`, `commune_key`, `id`, `fire_event_key`, `fire_id`, comme variables | quasi-identifiants (`fire_id` ne sert qu'à la jointure) |
| `lc_other` | colonne de bouclage des parts, hors des variables déclarées |
| `cause_key` | établie après coup |
| Feux récents ou voisins, nombre de feux du jour | périmètres non publiés au jour J (la climatologie de B3 ne lit que des années d'apprentissage, année du feu exclue) |
| Climatologie des grands feux comme variable | utilise la cible : n'entre que dans B3 et, par le score B3, dans B4 ; jamais dans le modèle complet, ses variantes ni B5 |
| Météo et FWI après J (après J-1 pour la variante J-1 et ses références) | postérieurs au départ ; seule exception, PP, B2-PP et B4-PP, jusqu'à J+2 |

Contrôles automatiques à écrire avec le code ; chacun fait échouer le programme.

| N° | Contrôle |
|---|---|
| C1 | La liste des colonnes de chaque modèle est exactement la liste blanche des sections 3 et 6, moins les absences déclarées : 80 en principale, 72 en J-1, 67 en NS, 96 en PP ; B2 et B2-J-1 : 3 ; B2-PP : 5 ; B4 et B4-J-1 : 4 ; B4-PP : 6 ; B5 : 66. |
| C2 | Décalage de jour maximal de la météo et du FWI : 0 en principale, -1 en J-1, +2 en PP ; date de chaque valeur égale à J plus le décalage. |
| C3 | Fin de la décade SPEI strictement avant J ; millésime d'occupation du sol inférieur à l'année du feu ; époque de population inférieure ou égale à l'année du feu. |
| C4 | Effectifs et positifs de 2018-2023, effectifs de 2024-2025, bijection entre les `fire_id` de chaque table de variables et les 21 909 feux de la population ; positifs du holdout vérifiés pendant le passage. |
| C5 | Aucune ligne de 2024-2025 dans un ajustement (hors recalage de lecture de la section 7) ni dans E ; E ne contient que des années d'apprentissage du pli, ou 2018-2023 au holdout, et jamais l'année du feu scoré. |
| C6 | Prédictions brutes du holdout (modèles et références) identiques quand la cible de 2024-2025 est supprimée ou permutée. |
| C7 | Étiquettes d'apprentissage permutées (graine 42) : compétence de Brier sur les plis inférieure à 0,01. |
| C8 | Empreintes des fichiers égales au manifeste ; versions de `lightgbm` et `scikit-learn` égales à celles citées. |

## 14. Exposition des années 2024-2025

Le holdout est gelé pour cette question, pas vierge pour le dépôt.

- L'étude de faisabilité a affiché des comptages : effectifs, classes de taille, positifs (y compris
  par groupe de pays et par an), blocs, couverture. Les taux de base de 2024-2025 sont donc connus.
- Une exploration préalable a affiché les quantiles bas et la médiane de surface par année, 2024-2025
  comprises, sans variable explicative.
- La carte de modèle Q2 utilise des surfaces jusqu'en 2025 ; le spike Q1 a testé sur 2022-2023.
- Le calcul de précision de la section 8 utilise les comptages du holdout.
- La part des feux de 2024-2025 sans occupation du sol a été comptée (section 4).

## 15. Limites à rappeler dans le verdict

Résultat conditionnel à l'atteinte de 30 ha ; rétrospectif (réanalyse, météo et FWI du jour J
supposés connus) ; position et variables locales tirées du centroïde final ; `FIREDATE` incertaine
(première détection le lendemain dans 10,5 % des cas contrôlés, sur 2019-2023 ; 2018 non contrôlé) ;
occupation du sol manquante en Turquie (10,3 % des feux de 2018-2023, 15,8 % de 2024-2025, avec 1 feu
moldave), sauf amendement 3 ; maturité inégale des étiquettes
(les périmètres 2016-2021 ont été retraités en bloc plus tard, ceux de 2024-2025 sont récents ; le
manifeste consigne la date de l'instantané) ; effort de cartographie variable par pays et par an ;
Ukraine, Russie, Afrique du Nord et Levant hors champ ; deux années de test ; feux groupés dans le
temps et l'espace ; millésimes statiques estimés après coup par leurs producteurs.

## 16. Amendements

### Amendement 1, 2026-11-30, avant tout entraînement

Suite à une revue critique du protocole. Aucun modèle ajusté, aucune donnée lue ; seul calcul refait :
la précision de la section 8, sur la même population synthétique. Le texte antérieur est celui du
commit `1a27d56`.

| N° | Changement (sections) | Avant | Raison |
|---|---|---|---|
| 1 | Formulation A retenue, condition 3 portée à G ≥ 0,02 sur 2024 et sur 2025 ; conditions 1, 2 (voir N° 9) et 4 conservées ; B calculée en lecture (0, 8, annexe) | choix ouvert ; condition 3 : G > 0 | G > 0 laisse passer une année au gain négligeable |
| 2 | Référence B4 et ses versions J-1 et PP ; G contre min(BS_B2, BS_B3, BS_B4), recalculé sur chaque réplicat (1, 3, 5, 6, 7) | G contre min(BS_B2, BS_B3) | sans B4, battre B2 et B3 séparément peut revenir à les additionner (leçon du modèle 3b du spike Q1) |
| 3 | Référence de lecture B5, jamais décisive (6, 7) | absente | voir ce que météo, FWI, SPEI-3 et mois donnent sans le pays ni les variables locales |
| 4 | B3 : dans les plis, E ne contient que les années d'apprentissage du pli, moins l'année scorée ; au holdout, E = 2018-2023 (6) | « années d'ajustement autres que a » | ôter toute ambiguïté sur les années lues pendant le réglage |
| 5 | Variante NS, sans les 13 colonnes statiques, et mention obligatoire si G(NS) < 0,05 (3, 8, 10) | absente | les variables locales viennent du centroïde du périmètre final, qui est déplacé là où le feu est allé |
| 6 | Mention obligatoire si G(J-1) < 0,05 ; contrôle consigné de l'écart entre `FIREDATE` et la détection VIIRS (2, 8) | J-1 en sensibilité seule | le jour J suppose une prévision parfaite et la date de départ est incertaine |
| 7 | Modalité « gain non reproduit sur les deux années » ; borne haute de G rapportée ; « pas de gain démontré » jamais écrit « pas de gain » (8) | deux modalités | distinguer un gain porté par une année d'une absence de preuve, qui n'est pas une preuve d'absence |
| 8 | Calibration en lecture : décomposition du Brier et G après recalage d'intercept (7, 8) | fiabilité seule | le taux de base passe de 7,2 % (2018-2023) à 8,7 % (holdout) : un gain de Brier peut tenir au niveau de calibration |
| 9 | Condition 2 sur la plus basse des deux bornes basses, bootstrap principal et S5 (7, 8, 10) | bootstrap principal ; S5 en sensibilité | les blocs semaine x pays supposent les pays d'une même semaine indépendants |
| 10 | E3 : permutation dans année x groupe de pays ; formulations interdites pour E2 à E4 ; E2 réduit à un écart de compétence, sans rapport ; formule propre à E5 (11) | permutation dans l'année ; rapport principale / PP ; « observé » en E5 | ne pas mélanger des groupes de pays différents, ne pas lire un écart comme une cause, ne pas surévaluer des comparaisons nombreuses |
| 11 | Limite sur la maturité des étiquettes ; date de l'instantané au manifeste (2, 15) | absente | 2016-2021 retraitées en bloc, 2024-2025 récentes |
| 12 | Borne de 3 000 itérations consignée ; `min_data_per_group=50` et `cat_smooth=10` fixés ; écarts de pays comptés (2, 5) | valeurs par défaut, non écrites | savoir si le budget a limité le réglage, écrire le traitement des pays, mesurer le remplacement du code EFFIS |

Mises en cohérence, pour qu'aucune section ne contredise ces changements :

- le G de J-1 est calculé contre B2-J-1, B3 et B4-J-1, ceux de NS et PP contre les références
  principales ; les mentions lisent la valeur sur le holdout réuni (3, 8) ;
- les modalités du verdict sont ordonnées ; quand seule la condition 4 échoue, aucune ne s'applique ;
  la rédaction du verdict rejoint la liste de la section 0 (0, 8) ;
- la formulation B, en lecture, prend le même G et garde sa borne basse sur le bootstrap principal (8) ;
- le recalage d'intercept s'applique au modèle et à B2, B3, B4 ; c'est la seule exception à
  l'interdiction d'ajuster sur 2024-2025 (7, 12, 13) ;
- compter les écarts de pays sur 2024-2025 est ajouté aux opérations permises ; le code EFFIS a aussi
  cet usage, les groupes de pays d'E3 et les résultats par pays (3, 12) ;
- le contrôle VIIRS est demandé sur 2018-2023, les sorties disponibles couvrent 2019-2023 (2) ;
- S4 recalcule `pays` et le score B3 à la position évaluée (10) ;
- les contrôles préalables sont consignés dans `out/pretraining_checks.md` (2, 9, 12) ;
- les sections amendées sont réécrites, l'historique git gardant le texte antérieur, alors que la
  version précédente demandait de laisser le texte d'origine en place (12) ;
- le tableau de précision est recalculé avec la nouvelle condition 3 (8, annexe).

### Amendement 2, 2026-11-30, avant tout entraînement

Aucun modèle ajusté, aucune donnée lue pour l'écrire. Les parts de manquants de l'occupation du sol
sont des comptages de couverture de l'extraction statique, permis par les sections 2 et 12. Le texte
antérieur est celui du commit `d603615`.

| N° | Changement (sections) | Avant | Raison |
|---|---|---|---|
| 1 | Formulation A, condition 3 à 0,02 et décisions de l'amendement 1 : décisions par délégation du propriétaire (0, 8) | non attribuées | délégation de l'arbitrage méthodologique par le propriétaire le 2026-11-30 |
| 2 | Clé de jointure `fire_id` = `fire_event_key`, bijection vérifiée avec les 21 909 feux (2, 13) | clé `id` | les tables de variables sont indexées par la clé de `fact_fireevent` |
| 3 | `lc_other` n'entre dans aucun modèle (3, 13) | non citée | colonne de bouclage, hors des variables déclarées |
| 4 | Occupation du sol absente en Turquie : passage avec les manquants, sauf rasters CORINE officiels avant le premier entraînement (amendement 3) ; sensibilité S6 ; limite (3, 4, 10, 12, 14, 15) | cas non prévu au-delà de la règle générale | la source ouverte ne couvre pas la Turquie ; écart de 5,5 points entre 2018-2023 et 2024-2025 |
| 5 | Contrôle de la date sur 2019-2023, limite écrite (2, 15) | demandé sur 2018-2023 | les sorties de la faisabilité ne couvrent pas 2018 |
| 6 | Les mises en cohérence de l'amendement 1 sont validées telles quelles | à relire | décision par délégation du propriétaire |

Mises en cohérence : S6 identifie la Turquie par le code EFFIS ; passé le premier entraînement, la
couverture de l'occupation du sol en Turquie n'est plus corrigée, ce qui restreint la section 12 ;
`fire_id` rejoint les variables interdites.

### Amendement 3, 2026-12-02, avant le passage unique

Le holdout n'est pas lu. Les chiffres cités sont ceux de `out/s4_results.csv` et `out/s4_facts.csv`,
calculés sur 2018-2023 seulement. Le critère, l'analyse principale et toutes les autres règles sont
inchangés. Le « amendement 3 » des sections 4 et 12 (rasters CORINE officiels pour la Turquie) n'a pas
été fait : la règle de la Turquie reste celle de l'amendement 2.

| N° | Changement (sections) | Avant | Raison |
|---|---|---|---|
| 1 | S4 est faite en développement, avant le passage, sur les plis (Espagne, Portugal, Grèce, 2021-2023, 1 412 feux dont 170 positifs à 500 ha) ; le verdict du passage la déclare « faite en développement » et renvoie à `out/s4_results.csv` ; pas de volet sur le holdout (10) | « non faite », extraction aux positions VIIRS à prévoir | l'extraction aux positions VIIRS a été faite (météo, FWI, SPEI-3, variables statiques, `pays` et score B3 à la position) |

Résultat, sans lecture au-delà des chiffres : G réuni 0,0531 aux centroïdes et 0,0566 aux positions
VIIRS, écart +0,0035 (intervalle à 95 % de -0,0097 à +0,0169, bootstrap par blocs semaine x pays, mêmes
tirages). Décalage entre centroïde et position VIIRS : médiane 0,38 km, moyenne 0,66 km, maximum
13,9 km ; 48 feux changent de cellule ERA5 et 8 de pays.

Limite : avec un décalage médian de 0,38 km et un disque de 5 km, S4 teste la position exacte, pas
l'emprise du périmètre final à l'intérieur du disque.

## Annexe : calcul de précision

Aucune donnée lue. Population synthétique : logit(m) = a + s_r z1 + s_e z2 ; la référence prédit
r = E[m | z1], le modèle m. Les moments sont intégrés par quadrature, l'écart type de G vient de la
méthode delta, multiplié par la racine du facteur de variance ; les probabilités de réussite utilisent
une loi normale par année. Les blocs de S5 ne sont pas modélisés.

```python
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

N, PI = 6813, 594 / 6813
x, w = np.polynomial.hermite_e.hermegauss(80)
w = w / w.sum()
P = w[:, None] * w[None, :]


def moments(s_r, s_e):
    def prob(a):
        return 1 / (1 + np.exp(-(a + s_r * x[:, None] + s_e * x[None, :])))

    m = prob(brentq(lambda a: (P * prob(a)).sum() - PI, -15, 5))
    r = (m * w).sum(axis=1, keepdims=True)
    noise = (P * m * (1 - m)).sum()
    bs_ref = noise + (P * (m - r) ** 2).sum()
    gain = 1 - noise / bs_ref
    d1 = (m - 1) ** 2 - (1 - gain) * (r - 1) ** 2
    d0 = m**2 - (1 - gain) * r**2
    mean = (P * (m * d1 + (1 - m) * d0)).sum()
    var = (P * (m * d1**2 + (1 - m) * d0**2)).sum() - mean**2
    return 1 - bs_ref / (PI * (1 - PI)), gain, np.sqrt(var / N) / bs_ref


z = np.random.default_rng(42).standard_normal((1_000_000, 2))
for skill in (0.03, 0.08):
    for target in (0.03, 0.05, 0.07, 0.10):
        s_r, s_e = 0.8, 0.0
        for _ in range(60):
            s_r = brentq(lambda s: moments(s, s_e)[0] - skill, 1e-4, 6)
            s_e = brentq(lambda s: moments(s_r, s)[1] - target, 1e-4, 6)
            if abs(moments(s_r, s_e)[0] - skill) < 1e-6:
                break
        _, g, se = moments(s_r, s_e)
        for factor in (1.0, 2.5):
            s = se * np.sqrt(factor)
            years = g + s * np.sqrt(2) * z
            pooled = years.mean(axis=1)
            a = ((pooled >= 0.05) & (pooled > 1.96 * s) & (years >= 0.02).all(axis=1)).mean()
            b = norm.sf((max(0.03, 1.96 * s * np.sqrt(2)) - g) / (s * np.sqrt(2))) ** 2
            print(f"skill {skill} gain {target} factor {factor}: half {1.96 * s:.4f}"
                  f" year {1.96 * s * np.sqrt(2):.4f} A {a:.3f} B {b:.3f}")
```
