# Escalade : protocole pré-enregistré (écrit avant le premier entraînement)

Question : au départ d'un feu, avec ce qu'on sait le jour J, peut-on dire s'il deviendra grand,
mieux que les références simples ?

Écrit le 2026-11-30, à partir des comptages de [FEASIBILITY.md](FEASIBILITY.md). Aucun modèle n'a
été entraîné et aucun lien entre variable explicative et cible n'a été mesuré.

## 0. Statut

**Un seul point reste ouvert : la formulation du critère (section 8, A ou B).** Le choix du
propriétaire est consigné en amendement 1 (section 16). Tant que cet amendement n'est pas commité,
aucun modèle (références comprises) n'est ajusté et aucune variable n'est croisée avec la cible.
C'est ce qu'on appelle ici le **premier entraînement**.

Après le premier entraînement, ne changent plus : la question, la population, la cible, le découpage,
les références et leur définition, les métriques, les intervalles, la formulation du critère et ses
seuils, la procédure du passage unique. Le reste ne change que par amendement daté (section 12).

## 1. Question et énoncé du résultat

La question est **conditionnelle** et **rétrospective** :

> Parmi les feux cartographiés par EFFIS qui ont atteint 30 ha, en Europe et en Turquie (Ukraine et
> Russie exclues), un modèle qui voit la météo réanalysée jusqu'au jour J, l'indice FWI, la
> sécheresse et les abords du point prédit-il mieux ceux qui atteindront 500 ha que la meilleure de
> deux références : « FWI du jour J, mois et pays » et « climatologie du lieu » ?

Tout énoncé du résultat reprend ces deux restrictions. La sélection à 30 ha utilise la surface
finale ; la réanalyse ERA5 n'est pas disponible le jour même.

## 2. Population, cible, découpage

- Source : périmètres EFFIS, tels que chargés par `common.load_perimeters` ; clé `id`.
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
des fichiers de variables, avec leurs effectifs, sont écrites dans `out/data_manifest.csv`. Ces
fichiers ne changent plus ensuite, sauf amendement. Les effectifs du tableau doivent être retrouvés
exactement.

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

- Le disque est centré sur le centroïde du périmètre final, faute de position de départ.
- `pays` : pays Natural Earth contenant le centroïde (`src/ingest/geo_ref.py`) ; si le point n'est
  dans aucun des 38 pays, le polygone le plus proche parmi eux (distance en EPSG:3035). Le code
  EFFIS (`country_key`) ne sert qu'à définir la population et les blocs du bootstrap.
- `pop_sum` : époque de population non postérieure à l'année du feu. Relief et routes sont des
  couches fixes, dont la date de la source est notée dans le manifeste.
- Une même source et un même calcul pour toutes les années. Deux sources météo mêlées exigent un
  amendement et un contrôle d'identité sur un échantillon commun avant le premier entraînement.

### Variantes (sensibilités, jamais décisives)

| Nom | Contenu | Colonnes | Références de comparaison |
|---|---|---|---|
| **J-1** | météo et FWI de J-7 à J-1 seulement ; le reste inchangé | 72 | B1 et B2 avec le FWI de J-1 à la place de J ; B3 inchangée |
| **PP**, prévision parfaite | les 80 colonnes plus météo et FWI de J+1 et J+2 | 96 | B1, B2, B3 de l'analyse principale, plus B2-PP (FWI de J, J+1 et J+2, mois, pays) |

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

## 5. Modèle complet et réglage

LightGBM 4.6.0 (version épinglée), classification binaire.

- Fixés : `objective=binary`, `learning_rate=0.02`, `bagging_fraction=0.8`, `bagging_freq=1`,
  `deterministic=true`, `force_row_wise=true`, `num_threads=6` ; `pays` déclarée catégorielle ;
  les autres paramètres à leur défaut. Aucune pondération des classes, aucun rééchantillonnage,
  aucune recalibration après coup.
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
  `feature_fraction`.
- **Réajustement** sur 2018-2023 (15 096 feux, 1 092 positifs) avec ce couple, sans ajuster le nombre
  d'itérations à la taille.
- **Graines** : la prédiction est la moyenne des probabilités de 10 modèles, graines 0 à 9
  (paramètre `seed`). Réglage en graine 42.
- **Même grille, même budget, mêmes plis, mêmes graines pour B2**, B2-PP et chaque variante. Chaque
  variante est réglée à nouveau par la même procédure.

Les scores de 2022-2023 servent au réglage et à l'exploration : ils sont optimistes et ne sont jamais
présentés comme un test.

## 6. Références

| Nom | Définition exacte |
|---|---|
| B0 | Part des feux de 500 ha ou plus sur les années d'ajustement, constante (pour le holdout : 1 092 / 15 096). Zéro de la compétence de Brier. |
| B1 | Régression logistique sans pénalité (`scikit-learn` 1.9.1, `penalty=None`) sur `log(1 + FWI de J)`. En complément, taux d'ajustement par classe de danger EFFIS (bornes 5,2 ; 11,2 ; 21,3 ; 38 ; 50). |
| B2 | LightGBM sur FWI de J, mois, pays (section 5). |
| B3 | Climatologie du lieu, formule ci-dessous. |

**B3.** Soit un feu à scorer, d'année a et de pays c, et E l'ensemble des feux de la population des
années d'ajustement autres que a. Sur E : p_g la part globale de grands feux ; N_c et K_c le nombre de
feux et de grands feux du pays c, d'où p_c = (K_c + 50 p_g) / (N_c + 50) ; n et k le nombre de feux et
de grands feux dont le centroïde est à R km ou moins (distance haversine, rayon terrestre 6 371 km).
La prédiction est **(k + m p_c) / (n + m)**. R (25, 50 ou 100 km) et m (10, 30 ou 100) sont choisis
par la log-loss moyenne des mêmes plis. `pays` est la variable de la section 3.

Sur le holdout, les années d'ajustement sont 2018-2023 pour 2024 comme pour 2025 : les étiquettes de
2024 ne servent jamais à scorer 2025.

## 7. Métriques et intervalles

Calculées sur le holdout réuni (2024-2025), puis sur 2024 et 2025.

- **Gain** (quantité du critère) : G = 1 - BS_modèle / min(BS_B2, BS_B3), où BS est le score de Brier.
  « La meilleure de B2 et B3 » est celle dont le BS est le plus bas **sur l'ensemble évalué** (et sur
  chaque réplicat du bootstrap) : elle n'est pas désignée à l'avance, le modèle doit battre les deux.
- Compétence de Brier de chaque modèle : 1 - BS / BS_B0.
- PR-AUC (`average_precision_score`) de chaque modèle, et son écart à la plus haute de B2 et B3.
- Fiabilité : 10 classes d'effectif égal par probabilité prédite, probabilité moyenne contre fréquence
  observée ; rapport entre positifs observés et prédits.
- **Intervalles** : bootstrap par blocs (semaine ISO x pays EFFIS ; 902 blocs sur le holdout),
  10 000 réplicats, `numpy.random.default_rng(42)`, tirage avec remise des blocs de l'ensemble évalué,
  mêmes tirages pour tous les modèles, intervalle à 95 % par percentiles (2,5 et 97,5). Les modèles ne
  sont pas réajustés dans le bootstrap : la variance d'apprentissage n'y est pas, la moyenne de
  10 graines n'en réduit que la part due aux graines.

## 8. Critère de décision

Comparaisons sur les valeurs non arrondies. « Borne basse » : percentile 2,5 de G.

### Formulation A (recommandée) : effet réuni, même sens chaque année

Le critère est atteint si les quatre conditions tiennent :

1. G sur 2024-2025 réunies **≥ 0,05** (5 % de score de Brier en moins) ;
2. borne basse de G sur 2024-2025 réunies **> 0** ;
3. G **> 0** sur 2024 et sur 2025, chacune séparément ;
4. BS_modèle < BS_B0 sur 2024-2025 réunies.

### Formulation B : effet reproduit chaque année

Le critère est atteint si, **sur 2024 et sur 2025 chacune** :

1. G **≥ 0,03** ;
2. borne basse de G de l'année **> 0** ;
3. BS_modèle < BS_B0.

Les valeurs réunies sont alors rapportées, sans décider.

### Précision attendue

Calcul sur une population **synthétique** (annexe), avec pour seules entrées les comptages du holdout
(6 813 feux, 594 positifs) : la référence voit une partie du signal, le modèle tout le signal. Deux
niveaux supposés de compétence de la meilleure référence (0,03 et 0,08). L'effet de grappe est encadré
par un facteur de variance de 1 (positifs indépendants) à 2,5 (594 / 235 blocs positifs,
FEASIBILITY.md section 7). Chaque cellule donne l'étendue sur ces deux facteurs. A et B : probabilité
d'atteindre le critère.

| Compétence de la référence | Gain vrai G | Compétence du modèle | Demi-largeur 95 %, réuni | Demi-largeur 95 %, une année | A | B |
|---|---|---|---|---|---|---|
| 0,03 | 0,03 | 0,059 | 0,011 à 0,017 | 0,015 à 0,024 | 0,00 à 0,01 | 0,25 |
| 0,03 | 0,05 | 0,078 | 0,014 à 0,023 | 0,020 à 0,032 | 0,50 | 0,75 à 0,95 |
| 0,03 | 0,07 | 0,098 | 0,017 à 0,027 | 0,024 à 0,039 | 0,93 à 0,99 | 0,89 à 1,00 |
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
- Le tableau suppose le même gain les deux années et ignore la variance d'apprentissage et les écarts
  de taux de base entre années : ces probabilités sont des ordres de grandeur, plutôt favorables.

### Recommandation : A

A demande un effet utile (5 %) mesuré avec toute la précision des 594 positifs, et la condition 3
empêche qu'une seule année porte le résultat. B accepte un effet plus petit (3 %) mais fait décider
deux échantillons deux fois plus petits, dont les taux de base diffèrent (7,5 % en 2024, 9,8 % en
2025) : l'échec peut venir d'une seule année par manque de précision. Le seuil de 5 % est face à deux
références qui connaissent le FWI, le mois, le pays ou le lieu : il n'est pas comparable aux 10 % du
spike Q1, atteints ou manqués face à un modèle de compétence presque nulle.

### Rédaction du verdict

- Toutes les conditions de la formulation retenue : **« critère atteint »**.
- Sinon : **« critère non atteint »**, suivi de « gain positif sous la barre » si la borne basse de G
  réuni est positive, de « pas de gain démontré » sinon. Pas d'autre qualificatif.
- La formulation non retenue est calculée et rapportée en lecture, sans effet sur le verdict.

## 9. Passage unique sur le holdout

1. Préalables, tous commités et poussés : amendement 1 ; manifeste des données ; code complet ;
   contrôles de la section 13 verts ; `EXPLORATORY.md` à jour ; répétition à blanc du programme entier
   avec 2022-2023 en pseudo-holdout (apprentissage 2018-2021). Les contrôles qui touchent la cible ou
   les prédictions de 2024-2025 (positifs de C4, C6) s'exécutent pendant le passage, avant tout calcul
   de métrique ; avant lui, ils sont éprouvés sur le pseudo-holdout.
2. Les fichiers de développement ne contiennent la cible que pour 2018-2023. La cible de 2024-2025
   n'est lue que par le programme de passage, sur option explicite.
3. **Une seule commande**, depuis un arbre git propre, sur un commit poussé. Elle refuse de démarrer si
   `out/holdout/` existe. Elle réajuste, prédit et calcule en une fois l'analyse principale, les
   variantes, les sensibilités et les analyses déclarées qui portent sur le holdout. Les métriques ne
   sont affichées et écrites qu'à la fin.
4. Le passage a lieu quels que soient les résultats de validation.
5. Arrêt avant qu'une métrique du holdout ait été écrite ou affichée : correction permise, consignée
   dans le verdict, puis relance.
6. Défaut découvert après : aucune correction ne remplace le verdict. Si une fuite ou une erreur de
   calcul est établie, le verdict devient **« invalide »** (ni atteint ni non atteint) ; le calcul
   corrigé peut être publié, avec l'original, comme exploratoire. Tout autre choix regretté
   (variables, réglage, seuil) ne rouvre rien.
7. Les sorties et le verdict sont commités tels quels, quel que soit le résultat.

## 10. Sensibilités déclarées

Toutes rapportées avec G et son intervalle, aucune ne change le verdict, aucune n'en remplace un.

| Nom | Contenu |
|---|---|
| J-1 | variante de la section 3 |
| PP | variante de la section 3 (limite haute rétrospective) |
| S1, 1 000 ha | cible à 1 000 ha ; modèle, B1, B2 et B3 réglés et réajustés sur cette cible |
| S2, juin à septembre | prédictions de l'analyse principale, métriques sur les seuls feux de juin à septembre ; B0 = taux de juin à septembre des années d'ajustement |
| S3, feux isolés | mêmes prédictions, sur les feux sans autre feu de la population à 10 km (puis 25 km) dont la date est entre J-7 et J ; B0 = taux des feux isolés des années d'ajustement. Le voisinage sert à choisir le sous-ensemble, jamais de variable |
| S4, position VIIRS | Espagne, Portugal, Grèce, feux des années de test des plis (2021-2023) ayant une détection VIIRS S-NPP à moins de 500 m du périmètre et à 5 jours près ; position = moyenne des détections du premier jour détecté. Les modèles des plis, ajustés sur les centroïdes, scorent les mêmes feux avec les variables au centroïde puis à la position VIIRS. Demande une extraction complémentaire : si elle n'est pas faite, c'est écrit. Pas de volet sur le holdout (VIIRS local jusqu'en 2023) |
| S5, blocs larges | intervalles de G refaits avec pour bloc la semaine ISO, tous pays réunis |

## 11. Ce qui reste intéressant si le critère échoue (exploratoire)

Analyses déclarées ici, rapportées quel que soit le verdict, toujours étiquetées « exploratoire ». Une
différence n'est dite **observée** que si son intervalle à 95 % (bootstrap par blocs) exclut zéro ;
sinon elle est rapportée comme non établie. Aucune correction pour comparaisons multiples, aucune
lecture causale, aucune ne rouvre le critère. « Plis 2022 et 2023 » : modèles ajustés sur les seules
années antérieures, réglages retenus, 10 graines.

| N° | Analyse | Mesure | Données |
|---|---|---|---|
| E1 | La question posée : mieux que le FWI seul ? | G du modèle complet contre B1, et de B2 contre B1 | holdout |
| E2 | Part qui se joue sur la météo à venir | compétence de Brier de PP moins celle de l'analyse principale, en points ; rapport principale / PP seulement si la borne basse de la compétence de PP est positive ; même écart entre B2-PP et B2, pour ce que le FWI seul en capte | plis 2022 et 2023, puis holdout |
| E3 | Quelles familles de variables comptent | importance par **permutation groupée** : les colonnes d'une famille de la section 3 permutées ensemble à l'intérieur de l'année, 20 permutations (graine 42), hausse relative du Brier. Famille observée : intervalle sur 2022-2023 réunies excluant zéro (perte par feu moyennée sur les permutations) et même signe chaque année. SHAP n'est pas utilisé | plis 2022 et 2023 (validation) |
| E4 | Contrôle d'E3, car les colonnes sont corrélées | ablation : chaque famille retirée, réajustement avec les hyperparamètres du modèle complet, écart de Brier | plis 2022 et 2023 |
| E5 | Par pays | G et compétence de Brier pour les pays avec 10 positifs ou plus sur le holdout | holdout |
| E6 | Lecture opérationnelle | part des grands feux parmi les 10 % de feux au risque prédit le plus haut, et précision de ce décile, pour le modèle, B2 et B3 | holdout |

Pour E2 : PP suppose une météo à venir parfaitement connue, J+1 et J+2 seulement, et beaucoup de feux
sont finis le jour même (82 % en 2023 ont `FINALDATE` égale à `FIREDATE`, FEASIBILITY.md section 3).
L'écart mesure ce que ces deux jours ajoutent à la prédiction, pas la part causale de la météo dans la
surface. Aucun feu n'est filtré sur sa durée.

## 12. Exploration et amendements

**Permis**, sur 2018-2023 seulement et après l'amendement 1 : contrôles de qualité, distributions,
croisements avec la cible, importances, essais d'autres variables, grilles ou algorithmes. Chaque
essai est consigné avec sa date dans `EXPLORATORY.md`. Aucun ne modifie à lui seul le modèle
confirmatoire.

**Permis sur 2024-2025 avant le passage** : compter les feux, vérifier la jointure et compter les
manquants par colonne. Rien d'autre.

**Interdit** : lire la cible de 2024-2025 hors du programme de passage ; regarder une distribution de
variable de 2024-2025 ; ajuster un modèle ou une référence avec une ligne de 2024-2025 ; utiliser 2026 ;
utiliser une variable de feux récents ou voisins, en exploration comme par amendement.

**Amendements** : tout changement après le commit de ce document est un amendement daté, motivé, ajouté
à la section 16 (le texte d'origine reste), commité et poussé **avant** le passage. Avant le premier
entraînement, il peut porter sur tout. Après, il peut porter sur les variables du modèle complet, la
grille, la source ou la correction d'une extraction, jamais sur la liste de la section 0. Une nouvelle
grille vaut aussi pour B2. Après l'ouverture du holdout, aucun amendement.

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
| `PROVINCE`, `COMMUNE`, `commune_key`, `id`, `fire_event_key` | quasi-identifiants |
| `cause_key` | établie après coup |
| Feux récents ou voisins, nombre de feux du jour | périmètres non publiés au jour J |
| Climatologie des grands feux comme variable | utilise la cible ; réservée à B3 |
| Météo et FWI après J (après J-1 pour la variante J-1) | postérieurs au départ ; seule exception, PP, jusqu'à J+2 |

Contrôles automatiques à écrire avec le code ; chacun fait échouer le programme.

| N° | Contrôle |
|---|---|
| C1 | La liste des colonnes de chaque modèle est exactement la liste blanche de la section 3 (80, 72, 96 colonnes, 3 pour B2, 5 pour B2-PP), moins les absences déclarées. |
| C2 | Décalage de jour maximal de la météo et du FWI : 0 en principale, -1 en J-1, +2 en PP ; date de chaque valeur égale à J plus le décalage. |
| C3 | Fin de la décade SPEI strictement avant J ; millésime d'occupation du sol inférieur à l'année du feu ; époque de population inférieure ou égale à l'année du feu. |
| C4 | Effectifs et positifs de 2018-2023, effectifs de 2024-2025, jointure une ligne par `id` ; positifs du holdout vérifiés pendant le passage. |
| C5 | Aucune ligne de 2024-2025 dans un ajustement ou dans l'ensemble E de B3 ; l'année du feu scoré est absente de E. |
| C6 | Prédictions du holdout identiques quand la cible de 2024-2025 est supprimée ou permutée. |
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

## 15. Limites à rappeler dans le verdict

Résultat conditionnel à l'atteinte de 30 ha ; rétrospectif (réanalyse, météo et FWI du jour J
supposés connus) ; position et variables locales tirées du centroïde final ; `FIREDATE` incertaine
(première détection le lendemain dans 10,5 % des cas contrôlés) ; effort de cartographie variable par
pays et par an ; Ukraine, Russie, Afrique du Nord et Levant hors champ ; deux années de test ; feux
groupés dans le temps et l'espace ; millésimes statiques estimés après coup par leurs producteurs.

## 16. Amendements

Aucun à ce jour. L'amendement 1, à venir, consigne la formulation du critère retenue.

## Annexe : calcul de précision

Aucune donnée lue. Population synthétique : logit(m) = a + s_r z1 + s_e z2 ; la référence prédit
r = E[m | z1], le modèle m. Les moments sont intégrés par quadrature, l'écart type de G vient de la
méthode delta, multiplié par la racine du facteur de variance ; les probabilités de réussite utilisent
une loi normale par année.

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
            a = ((pooled >= 0.05) & (pooled > 1.96 * s) & (years > 0).all(axis=1)).mean()
            b = norm.sf((max(0.03, 1.96 * s * np.sqrt(2)) - g) / (s * np.sqrt(2))) ** 2
            print(f"skill {skill} gain {target} factor {factor}: half {1.96 * s:.4f}"
                  f" year {1.96 * s * np.sqrt(2):.4f} A {a:.3f} B {b:.3f}")
```
