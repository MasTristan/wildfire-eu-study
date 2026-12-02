"""Constants of the pre-registered protocol (PROTOCOL.md, amendments 1 and 2).

Everything the other m*.py modules treat as fixed lives here, so that the text
and the code can be compared in one place. The tests pin these values.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import common


class CheckFailed(RuntimeError):
    """One of the automatic checks of section 13, or a rule of sections 2 to 4, failed."""


def require(condition: bool, rule: str) -> None:
    if not condition:
        raise CheckFailed(rule)


# ---------------------------------------------------------------- population, target (section 2)
TARGET_HA = {"y500": 500, "y1000": 1000}
MAIN_TARGET = "y500"
POPULATION_SIZE = 21_909
EXPECTED_COUNTS = {  # C4
    "train": {"years": common.TRAIN_YEARS, "fires": 9_440, "y500": 681, "y1000": 301},
    "valid": {"years": common.VALID_YEARS, "fires": 5_656, "y500": 411, "y1000": 202},
    "holdout": {"years": common.HOLDOUT_YEARS, "fires": 6_813, "y500": 594, "y1000": 310},
}
DEVELOPMENT_YEARS = common.TRAIN_YEARS + common.VALID_YEARS

# ---------------------------------------------------------------- variables (section 3)
WEATHER = ("tmax", "tmean", "rh_min", "wind10_mean", "wind10_max", "gust_max", "precip_sum")
MANDATORY_WEATHER = ("tmax", "rh_min", "wind10_mean", "precip_sum")
FWI, SPEI, MONTH, COUNTRY, B3_SCORE = "fwi", "spei3", "month", "pays", "b3_score"
RELIEF = ("elev_mean", "elev_std", "slope_mean")
LAND_COVER = ("lc_broadleaf", "lc_conifer", "lc_mixed", "lc_shrub_sclero", "lc_transitional", "lc_grass",
              "lc_agri", "lc_artificial")
PEOPLE_ROADS = ("pop_sum", "road_density")
STATIC = RELIEF + LAND_COVER + PEOPLE_ROADS
EXCLUDED_STATIC = ("lc_other",)  # closing share of the land cover, never a model variable
COUNTRY_CODES = tuple(sorted(c for g in common.EUROPE_GROUPS for c in common.GROUPS[g]))
SPEI_LIMIT = 5.0  # the product fills cells outside its mask with infinities or implausible values

ANTECEDENT = tuple(range(-7, 0))  # J-7 to J-1
UP_TO_J = (*ANTECEDENT, 0)
LEAD = (1, 2)  # J+1 and J+2, perfect forecast variant only


def day_label(offset: int) -> str:
    """Suffix of a daily column: jm7 .. jm1, j0, jp1, jp2."""
    if offset == 0:
        return "j0"
    return f"jm{-offset}" if offset < 0 else f"jp{offset}"


def column(variable: str, offset: int) -> str:
    return f"{variable}_{day_label(offset)}"


def offset_of(name: str) -> int | None:
    """Day offset of a daily weather or FWI column, None for any other column."""
    variable, _, label = name.rpartition("_")
    if variable not in (*WEATHER, FWI):
        return None
    for offset in (*UP_TO_J, *LEAD):
        if label == day_label(offset):
            return offset
    raise CheckFailed(f"unknown day label in column {name}")


def weather_columns(offsets: Iterable[int]) -> tuple[str, ...]:
    return tuple(column(v, o) for o in offsets for v in WEATHER)


def fwi_columns(offsets: Iterable[int]) -> tuple[str, ...]:
    return tuple(column(FWI, o) for o in offsets)


def _full(offsets: tuple[int, ...]) -> tuple[str, ...]:
    return (*weather_columns(offsets), *fwi_columns(offsets), SPEI, *STATIC, MONTH, COUNTRY)


def _fwi_reference(offsets: tuple[int, ...]) -> tuple[str, ...]:
    return (*fwi_columns(offsets), MONTH, COUNTRY)


# whitelists of the LightGBM models (sections 3 and 6)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": _full(UP_TO_J),
    "full_j1": _full(ANTECEDENT),
    "full_ns": tuple(c for c in _full(UP_TO_J) if c not in STATIC),
    "full_pp": _full((*UP_TO_J, *LEAD)),
    "b2": _fwi_reference((0,)),
    "b2_j1": _fwi_reference((-1,)),
    "b2_pp": _fwi_reference((0, *LEAD)),
    "b4": (*_fwi_reference((0,)), B3_SCORE),
    "b4_j1": (*_fwi_reference((-1,)), B3_SCORE),
    "b4_pp": (*_fwi_reference((0, *LEAD)), B3_SCORE),
    "b5": tuple(c for c in _full(UP_TO_J) if c not in (*STATIC, COUNTRY)),
}
COLUMN_COUNTS = {  # C1
    "full": 80, "full_j1": 72, "full_ns": 67, "full_pp": 96, "b2": 3, "b2_j1": 3, "b2_pp": 5,
    "b4": 4, "b4_j1": 4, "b4_pp": 6, "b5": 66,
}
MAX_OFFSET = {  # C2
    "full": 0, "full_j1": -1, "full_ns": 0, "full_pp": 2, "b2": 0, "b2_j1": -1, "b2_pp": 2,
    "b4": 0, "b4_j1": -1, "b4_pp": 2, "b5": 0,
}
# logistic references on the FWI of one day
B1_COLUMNS = {"b1": column(FWI, 0), "b1_j1": column(FWI, -1)}
# families of section 3, for the grouped importance (E3) and the ablation (E4)
FAMILIES: dict[str, tuple[str, ...]] = {
    "weather_j": weather_columns((0,)),
    "weather_before_j": weather_columns(ANTECEDENT),
    "fwi": fwi_columns(UP_TO_J),
    "drought": (SPEI,),
    "relief": RELIEF,
    "land_cover": LAND_COVER,
    "population_roads": PEOPLE_ROADS,
    "month": (MONTH,),
    "country": (COUNTRY,),
}
MANDATORY = (*fwi_columns(UP_TO_J), *(column(v, o) for o in UP_TO_J for v in MANDATORY_WEATHER), MONTH, COUNTRY)
LEAD_REQUIRED = (*fwi_columns(LEAD), *(column(v, o) for o in LEAD for v in MANDATORY_WEATHER))
MISSING_LIMIT = 0.20  # a column missing on more than this share of 2018-2023 is treated as absent
HOLDOUT_GAP_LIMIT = 0.05  # extra missing share tolerated on the evaluated years


# ---------------------------------------------------------------- splits (sections 2, 5, 9)
@dataclass(frozen=True)
class Split:
    name: str
    fit_years: tuple[int, ...]
    folds: tuple[tuple[tuple[int, ...], int], ...]  # (training years, test year)
    eval_years: tuple[int, ...]


HOLDOUT_SPLIT = Split(
    "holdout", DEVELOPMENT_YEARS,
    (((2018, 2019, 2020), 2021), ((2018, 2019, 2020, 2021), 2022), ((2018, 2019, 2020, 2021, 2022), 2023)),
    common.HOLDOUT_YEARS,
)
# dry run on 2022-2023 (section 9). The protocol does not list its folds: two rolling folds inside
# 2018-2021, because B3 needs at least two fit years once the scored year is left out.
REHEARSAL_SPLIT = Split(
    "rehearsal", common.TRAIN_YEARS, (((2018, 2019), 2020), ((2018, 2019, 2020), 2021)), common.VALID_YEARS,
)
EXPLORATORY_FOLDS = 2  # E2 to E4 use the last two folds (test years 2022 and 2023 at the holdout)


# ---------------------------------------------------------------- tuning (section 5)
@dataclass(frozen=True)
class Settings:
    """Protocol values by default; the tests shrink them to run on small synthetic frames."""

    num_leaves: tuple[int, ...] = (7, 15, 31)
    min_data_in_leaf: tuple[int, ...] = (50, 200)
    lambda_l2: tuple[float, ...] = (1.0, 10.0)
    feature_fraction: tuple[float, ...] = (0.7, 1.0)
    max_iterations: int = 3_000
    tuning_seed: int = 42
    seeds: tuple[int, ...] = tuple(range(10))
    num_threads: int = 6
    b3_radii_km: tuple[float, ...] = (25.0, 50.0, 100.0)
    b3_weights: tuple[float, ...] = (10.0, 30.0, 100.0)
    replicates: int = 10_000
    bootstrap_seed: int = 42
    permutations: int = 20
    permutation_seed: int = 42


PROTOCOL_SETTINGS = Settings()
FIXED_PARAMS = {
    "objective": "binary", "learning_rate": 0.02, "bagging_fraction": 0.8, "bagging_freq": 1,
    "min_data_per_group": 50, "cat_smooth": 10, "deterministic": True, "force_row_wise": True,
}
LIBRARY_VERSIONS = {"lightgbm": "4.6.0", "scikit-learn": "1.9.1"}  # C8

# ---------------------------------------------------------------- references (section 6)
DANGER_BOUNDS = (5.2, 11.2, 21.3, 38.0, 50.0)
B3_PRIOR = 50.0
EARTH_RADIUS_KM = 6371.0

# ---------------------------------------------------------------- metrics and criterion (sections 7, 8)
RELIABILITY_BINS = 10
GAIN_MIN = 0.05  # condition 1
GAIN_YEAR_MIN = 0.02  # condition 3
GAIN_B_MIN = 0.03  # formulation B, reading only
MENTION_MIN = 0.05
CALIBRATION_GAIN_MIN = 0.02
MENTIONS = {
    "ns": "porté par les variables locales tirées du centroïde du périmètre final",
    "j1": "non confirmé sans la météo du jour J",
}
PERMUTED_SKILL_LIMIT = 0.01  # C7


# ---------------------------------------------------------------- analyses and sensitivities
@dataclass(frozen=True)
class Analysis:
    name: str
    target: str
    model: str
    references: tuple[str, ...]  # G is measured against the best of these
    readings: tuple[str, ...]  # reported, never decisive


ANALYSES = {
    a.name: a for a in (
        Analysis("main", "y500", "full", ("b2", "b3", "b4"), ("b1", "b5")),
        Analysis("j1", "y500", "full_j1", ("b2_j1", "b3", "b4_j1"), ("b1_j1",)),
        Analysis("ns", "y500", "full_ns", ("b2", "b3", "b4"), ("b1",)),
        Analysis("pp", "y500", "full_pp", ("b2", "b3", "b4"), ("b1", "b2_pp", "b4_pp")),
        Analysis("s1", "y1000", "full", ("b2", "b3", "b4"), ("b1", "b5")),
    )
}
SUMMER_MONTHS = (6, 7, 8, 9)
ISOLATION_RADII_KM = (10, 25)
ISOLATION_DAYS = 7
SENSITIVITIES: dict[str, dict[str, str]] = {  # section 10
    "J-1": {"analysis": "j1"},
    "NS": {"analysis": "ns"},
    "PP": {"analysis": "pp"},
    "S1": {"analysis": "s1"},
    "S2": {"analysis": "main", "subset": "june_september"},
    "S3_10km": {"analysis": "main", "subset": "isolated_10km"},
    "S3_25km": {"analysis": "main", "subset": "isolated_25km"},
    "S4": {"status": "faite en développement (plis 2021-2023, ES, PT, GR), voir out/s4_results.csv ; "
           "pas de volet sur le holdout"},
    "S5": {"analysis": "main", "blocks": "week"},
    "S6": {"analysis": "main", "subset": "without_turkey"},
}
