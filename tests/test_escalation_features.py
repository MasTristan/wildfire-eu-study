"""Feature table of the escalation question: protocol columns, joins, missing rules and checks C1 to C4."""

import geopandas as gpd
import m00_spec as spec
import m01_features as features
import numpy as np
import pandas as pd
import pytest
import shapely
from m00_spec import CheckFailed


def test_column_whitelists_match_the_protocol():
    counts = {name: len(columns) for name, columns in spec.FEATURE_SETS.items()}
    assert counts == {"full": 80, "full_j1": 72, "full_ns": 67, "full_pp": 96, "b2": 3, "b2_j1": 3, "b2_pp": 5,
                      "b4": 4, "b4_j1": 4, "b4_pp": 6, "b5": 66}
    for name in spec.FEATURE_SETS:
        columns = features.model_columns(name, [])
        assert "lc_other" not in columns
        assert not {"y500", "y1000", "area_ha", "country_key", "fire_id", "lat", "lon"} & set(columns)
    assert len(spec.STATIC) == 13 and len(spec.COUNTRY_CODES) == 38
    assert list(spec.COUNTRY_CODES) == sorted(spec.COUNTRY_CODES)
    assert sorted(c for members in spec.FAMILIES.values() for c in members) == sorted(spec.FEATURE_SETS["full"])
    assert not set(spec.FEATURE_SETS["full_ns"]) & set(spec.STATIC)
    assert not set(spec.FEATURE_SETS["b5"]) & {*spec.STATIC, "pays"}
    assert "fwi_j0" not in spec.FEATURE_SETS["b4_j1"] and "fwi_jm1" in spec.FEATURE_SETS["b4_j1"]
    assert "b3_score" not in {c for n, s in spec.FEATURE_SETS.items() if not n.startswith("b4") for c in s}


def test_no_column_reaches_past_the_allowed_day(monkeypatch):
    broken = ("fwi_jp1", *spec.FEATURE_SETS["full"][1:])  # still 80 columns, one of them from J+1
    monkeypatch.setitem(spec.FEATURE_SETS, "full", broken)
    with pytest.raises(CheckFailed, match="C2"):
        features.model_columns("full", [])


def perimeters() -> pd.DataFrame:
    years = [2018, 2023, 2024, 2025, 2025]
    return pd.DataFrame({
        "id": [str(k) for k in range(5)], "date": pd.to_datetime([f"{a}-07-15" for a in years]), "year": years,
        "group": ["iberie"] * 4 + ["ukraine_russie"], "country_key": ["ES"] * 4 + ["UA"],
        "area_ha": [600.0, 40.0, 5000.0, 20.0, 900.0], "lon": [-4.0] * 5, "lat": [40.0] * 5,
    })


def test_population_hides_the_holdout_target():
    out = features.population_frame(perimeters())
    # the 20 ha fire is under the floor and the Ukrainian one outside the study area
    assert list(out["fire_id"]) == ["EFFIS_0", "EFFIS_1", "EFFIS_2"]
    assert "area_ha" not in out.columns
    assert list(out["y500"][:2]) == [1.0, 0.0]
    assert out.loc[out["year"] == 2024, ["y500", "y1000"]].isna().all().all()


def test_counts_check_the_population_and_the_development_positives():
    out = features.population_frame(perimeters())
    expected = {"train": {"years": (2018,), "fires": 1, "y500": 1, "y1000": 0},
                "holdout": {"years": (2024, 2025), "fires": 1, "y500": 1, "y1000": 1}}
    features.check_counts(out, ("train",), expected, size=3)
    with pytest.raises(CheckFailed, match="unreadable"):
        features.check_counts(out, ("train", "holdout"), expected, size=3)
    with pytest.raises(CheckFailed, match="population"):
        features.check_counts(out, ("train",), expected, size=4)
    expected["train"]["y500"] = 0
    with pytest.raises(CheckFailed, match="positives"):
        features.check_counts(out, ("train",), expected, size=3)


def fires() -> pd.DataFrame:
    years = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
    return pd.DataFrame({
        "fire_id": [f"EFFIS_{k}" for k in range(len(years))],
        "date": pd.to_datetime([f"{a}-08-05" for a in years]), "year": years,
        "group": "iberie", "country_key": "ES", "lon": np.linspace(-4.0, -3.0, len(years)), "lat": 40.0,
    })


def weather(table: pd.DataFrame, offsets=(*spec.UP_TO_J, *spec.LEAD)) -> pd.DataFrame:
    rows = []
    for fire in table.itertuples():
        for offset in offsets:
            values = {v: float(offset) + k for k, v in enumerate(spec.WEATHER)}
            rows.append({"fire_id": fire.fire_id, "offset": offset, "date": fire.date + pd.Timedelta(days=offset),
                         **values, "fwi": 10.0 + offset, "spei3": 0.5})
    return pd.DataFrame(rows)


def static(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "fire_id": table["fire_id"], **{c: 1.0 for c in spec.STATIC}, "lc_other": 0.1,
        "lc_vintage": np.where(table["year"] == 2018, 2012, 2018),
        "pop_epoch": np.where(table["year"] < 2020, 2015, 2020),
    })


def polygons() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"country_key": ["ES", "PT"]},
                            geometry=[shapely.box(-5.0, 39.0, -2.0, 41.0), shapely.box(-10.0, 37.0, -8.0, 42.0)],
                            crs="EPSG:4326")


def everywhere(value: float):
    return lambda date: np.full((105, 141), value)


def half(starts, lon, lat) -> np.ndarray:
    return np.full(len(starts), 0.5)


def build(table, delivered, fixed=None) -> features.Assembly:
    return features.assemble(table, delivered, static(table) if fixed is None else fixed, polygons(),
                             everywhere(7.0), half)


def test_assembly_builds_every_protocol_column():
    table = fires()
    out = build(table, weather(table).sample(frac=1, random_state=0))
    assert not out.absences and out.pp_available
    assert set(spec.FEATURE_SETS["full_pp"]) <= set(out.frame.columns)
    assert "lc_other" not in out.frame.columns and len(out.frame) == len(table)
    row = out.frame.set_index("fire_id").loc["EFFIS_3"]
    assert row["tmax_jm7"] == -7.0 and row["precip_sum_jp2"] == 8.0 and row["fwi_j0"] == 10.0
    assert row["month"] == 8 and spec.COUNTRY_CODES[row["pays"]] == "ES"


@pytest.mark.parametrize("fault, match", [
    (lambda w: w.assign(date=w["date"] + pd.Timedelta(days=1)), "C2"),
    (lambda w: pd.concat([w, w.iloc[:1]]), "C2"),
    (lambda w: w.drop(index=w.index[3]), "C2"),
    (lambda w: w[w["fire_id"] != "EFFIS_0"], "C4"),
    (lambda w: w.assign(spei3=np.arange(len(w), dtype=float)), "C2"),
    (lambda w: w.assign(spei3=1.5), "C3"),
])
def test_faulty_weather_deliveries_are_refused(fault, match):
    table = fires()
    with pytest.raises(CheckFailed, match=match):
        build(table, fault(weather(table)))


def test_static_checks():
    table = fires()
    fixed = static(table)
    with pytest.raises(CheckFailed, match="C3"):
        features.static_features(fixed.assign(lc_vintage=table["year"]), table)
    with pytest.raises(CheckFailed, match="C3"):
        features.static_features(fixed.assign(pop_epoch=table["year"] + 1), table)
    with pytest.raises(CheckFailed, match="C4"):
        features.static_features(fixed.iloc[1:], table)
    assert list(features.static_features(fixed, table).columns) == list(spec.STATIC)


def test_missing_variable_rules():
    table = fires()
    delivered = weather(table).drop(columns="gust_max")
    delivered.loc[delivered["fire_id"].isin(["EFFIS_0", "EFFIS_1"]) & (delivered["offset"] == -2), "tmean"] = np.nan
    out = build(table, delivered)
    # an absent variable, and a column missing on 2 of the 6 fires of 2018-2023
    assert "gust_max_j0" in out.absences and "tmean_jm2" in out.absences and "tmean_jm1" not in out.absences
    assert "tmean_jm2" not in out.frame.columns
    assert len(features.model_columns("full", out.absences)) == 80 - 8 - 1
    assert out.pp_available

    with pytest.raises(CheckFailed, match="mandatory"):
        build(table, weather(table).drop(columns="rh_min"))
    delivered = weather(table)
    delivered.loc[delivered["fire_id"].isin(["EFFIS_0", "EFFIS_1"]) & (delivered["offset"] == 0), "tmax"] = np.nan
    with pytest.raises(CheckFailed, match="mandatory"):
        build(table, delivered)
    # a gap on the holdout alone changes nothing: it is only counted
    delivered = weather(table)
    delivered.loc[delivered["fire_id"] == "EFFIS_6", "tmax"] = np.nan
    out = build(table, delivered)
    assert not out.absences
    coverage = features.holdout_coverage(out.frame, spec.DEVELOPMENT_YEARS, (2024, 2025), ["tmax_j0", "rh_min_j0"])
    assert list(coverage["beyond_tolerance"]) == [True, False]


def test_without_the_following_days_only_the_perfect_forecast_variant_goes():
    table = fires()
    out = build(table, weather(table, offsets=range(-7, 1)))
    assert not out.pp_available and "fwi_jp1" in out.absences
    assert len(features.model_columns("full", out.absences)) == 80


def test_fwi_substitution_takes_the_nearest_valid_point_of_the_same_day():
    table = fires().iloc[:2].assign(lon=-4.0, lat=40.0)
    wide = pd.DataFrame({"fwi_j0": [np.nan, 3.0], "fwi_jm1": [np.nan, np.nan]},
                        index=pd.Index(table["fire_id"], name="fire_id"))
    i, j = int((72.0 - 40.0) / 0.5), int((-4.0 + 25.0) / 0.5)

    def day(date):
        if date == pd.Timestamp("2019-08-04"):
            return None  # day absent from the files
        cube = np.full((105, 141), np.nan)
        cube[i, j + 2] = 11.0 + date.day  # one degree east
        cube[i - 10, j] = 99.0  # five degrees north
        return cube

    out, report = features.substitute_fwi(wide, table, day)
    assert out.loc["EFFIS_0", "fwi_j0"] == 16.0 and out.loc["EFFIS_1", "fwi_j0"] == 3.0
    assert out.loc["EFFIS_0", "fwi_jm1"] == 15.0 and np.isnan(out.loc["EFFIS_1", "fwi_jm1"])
    assert report["asked"] == 3 and report["filled"] == 2 and 80 < report["max_distance_km"] < 90


def test_spei_dekad_ends_strictly_before_the_start_date():
    dates = pd.DatetimeIndex(["2021-07-01", "2021-07-10", "2021-07-11", "2021-07-20", "2021-07-21", "2021-07-31",
                              "2021-03-01", "2021-01-05"])
    expected = ["2021-06-21", "2021-06-21", "2021-07-01", "2021-07-01", "2021-07-11", "2021-07-11",
                "2021-02-21", "2020-12-21"]
    assert list(features.closed_dekad_start(dates)) == list(pd.to_datetime(expected))


def test_countries_fall_back_to_the_nearest_study_polygon():
    codes = features.assign_countries([-4.0, -9.0, -7.9, -1.0], [40.0, 40.0, 40.0, 40.0], polygons())
    assert list(codes) == ["ES", "PT", "PT", "ES"]
