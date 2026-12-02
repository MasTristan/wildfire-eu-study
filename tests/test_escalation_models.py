"""References, tuning procedure, metrics and verdict of the escalation protocol."""

from dataclasses import replace

import m00_spec as spec
import m02_references as references
import m03_model as model
import m04_metrics as metrics
import m06_pipeline as pipeline
import numpy as np
import pandas as pd
import pytest
from m00_spec import CheckFailed


def test_protocol_settings_are_the_pre_registered_ones():
    s = spec.PROTOCOL_SETTINGS
    assert len(model.grid(s)) == 24 and s.max_iterations == 3000 and s.tuning_seed == 42
    assert s.seeds == tuple(range(10)) and s.num_threads == 6
    assert s.replicates == 10_000 and s.bootstrap_seed == 42 and s.permutations == 20
    assert s.b3_radii_km == (25, 50, 100) and s.b3_weights == (10, 30, 100)
    p = model.parameters(model.grid(s)[0], s, 3)
    assert p["learning_rate"] == 0.02 and p["bagging_fraction"] == 0.8 and p["bagging_freq"] == 1
    assert p["min_data_per_group"] == 50 and p["cat_smooth"] == 10 and p["deterministic"] and p["force_row_wise"]
    assert p["seed"] == 3 and "scale_pos_weight" not in p and "is_unbalance" not in p
    assert [len(f[0]) for f in spec.HOLDOUT_SPLIT.folds] == [3, 4, 5]
    assert [f[1] for f in spec.HOLDOUT_SPLIT.folds] == [2021, 2022, 2023]
    assert (spec.GAIN_MIN, spec.GAIN_YEAR_MIN, spec.MENTION_MIN) == (0.05, 0.02, 0.05)


def test_b1_fills_missing_fwi_with_the_fit_median():
    rng = np.random.default_rng(0)
    fwi = rng.gamma(2.0, 9.0, 400)
    y = (rng.random(400) < fwi / (fwi + 60)).astype(float)
    p = references.b1_predict(fwi, y, np.array([np.nan, np.median(fwi), 1.0, 80.0]))
    assert p[0] == pytest.approx(p[1]) and p[2] < p[1] < p[3]
    rates = references.danger_class_rates(np.array([0.0, 5.2, 60.0, np.nan]), np.array([0, 1, 1, 1]))
    assert list(rates["fires"].fillna(0)) == [1, 1, 0, 0, 0, 1]


def b3_frame() -> pd.DataFrame:
    es, pt = spec.COUNTRY_CODES.index("ES"), spec.COUNTRY_CODES.index("PT")
    return pd.DataFrame({
        # scored fire (2020), two neighbours within 25 km, one far Spanish fire, one Portuguese fire,
        # and a large fire of the scored year next to it
        "year": [2020, 2018, 2019, 2018, 2019, 2020],
        "lat": [40.0, 40.1, 40.0, 43.0, 39.0, 40.01], "lon": [-4.0, -4.0, -4.1, -4.0, -8.0, -4.0],
        "pays": [es, es, es, es, pt, es],
        "y500": [np.nan, 1.0, 0.0, 0.0, 1.0, 1.0],
    })


def test_b3_matches_the_formula_and_leaves_the_year_of_the_fire_out():
    frame = b3_frame()
    hood = references.Neighbours(frame, (25.0,))
    y = frame["y500"].to_numpy()
    got = references.b3_scores(hood, y, (2018, 2019), 25.0, 10.0)
    share = 2 / 4
    p_country = (1 + 50 * share) / (3 + 50)  # three Spanish fires in E, one large
    assert got[0] == pytest.approx((1 + 10 * p_country) / (2 + 10))
    # a fit row of 2018 only reads 2019
    share_2019 = 1 / 2
    p_es = (0 + 50 * share_2019) / (1 + 50)
    assert got[1] == pytest.approx((0 + 10 * p_es) / (1 + 10))
    # the label of the scored year, present or absent, changes nothing
    other = y.copy()
    other[[0, 5]] = [1.0, 0.0]
    assert references.b3_scores(hood, other, (2018, 2019), 25.0, 10.0)[0] == got[0]
    with pytest.raises(CheckFailed, match="C5"):
        references.b3_scores(hood, y, (2018, 2020), 25.0, 10.0)


def test_no_fit_may_use_an_evaluated_or_unreadable_year():
    frame = pd.DataFrame({"year": [2018, 2019, 2024]})
    y = np.array([0.0, 1.0, 1.0])
    split = spec.HOLDOUT_SPLIT
    assert list(model.training_rows(frame, y, (2018, 2019), split)) == [0, 1]
    with pytest.raises(CheckFailed, match="C5"):
        model.training_rows(frame, y, (2018, 2024), split)
    with pytest.raises(CheckFailed, match="C5"):
        model.training_rows(frame, y, (2018, 2022), spec.REHEARSAL_SPLIT)
    with pytest.raises(CheckFailed, match="C5"):
        model.training_rows(frame, np.array([np.nan, 1.0, 1.0]), (2018,), split)


def test_ties_between_combinations_follow_the_protocol_order():
    base = model.Choice(15, 50, 1.0, 1.0, 100, 0.2, False)
    assert model.best_of([base, replace(base, log_loss=0.19, iterations=900)]).iterations == 900
    for better in (replace(base, iterations=99), replace(base, num_leaves=7), replace(base, min_data_in_leaf=200),
                   replace(base, lambda_l2=10.0), replace(base, feature_fraction=0.7)):
        assert model.best_of([base, better]) == better
        assert model.best_of([better, base]) == better


def test_isolated_fires_have_no_earlier_neighbour_in_the_week():
    frame = pd.DataFrame({
        "lat": [40.0, 40.02, 40.0, 45.0], "lon": [-4.0, -4.0, -4.02, 3.0],
        "date": pd.to_datetime(["2020-07-01", "2020-07-08", "2020-07-20", "2020-07-08"]),
    })
    # the second fire has one a week before it; the first only has later ones
    assert list(pipeline.isolated(frame, 10)) == [True, False, True, True]


def test_gain_takes_the_best_reference_in_every_replicate():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = {"m": y * 0.8 + 0.1, "a": np.array([0.9, 0.1, 0.5, 0.5]), "b": np.array([0.5, 0.5, 0.9, 0.1])}
    assert metrics.gain(p, y, "m", ("a", "b")) == pytest.approx(1 - 0.01 / 0.13)
    boot = metrics.BlockBootstrap(np.array(["w1", "w1", "w2", "w2"]), 200, 42)
    samples = metrics.gain_replicates(boot, p, y, "m", ("a", "b"))
    # a replicate made of one block only: the reference that is good on it sets the bar
    only_one_block = boot.counts[:, 0] != boot.counts[:, 1]
    full = (np.abs(boot.counts[:, 0] - boot.counts[:, 1]) == 2)
    assert only_one_block.any() and np.allclose(samples[full], 1 - 0.01 / 0.01)
    again = metrics.BlockBootstrap(np.array(["w1", "w1", "w2", "w2"]), 200, 42)
    assert np.array_equal(boot.counts, again.counts) and (boot.counts.sum(axis=1) == 2).all()


def test_blocks_are_iso_weeks_by_country():
    dates = pd.Series(pd.to_datetime(["2024-12-30", "2025-01-02", "2024-07-01"]))
    country = pd.Series(["ES", "ES", "PT"])
    assert list(metrics.block_keys(dates, country)) == ["2025-W01-ES", "2025-W01-ES", "2024-W27-PT"]
    assert list(metrics.block_keys(dates, country, "week")) == ["2025-W01", "2025-W01", "2024-W27"]


def test_calibration_readings():
    rng = np.random.default_rng(1)
    p = rng.beta(1, 8, 1000)
    y = (rng.random(1000) < p).astype(float)
    parts = metrics.brier_decomposition(p, y)
    total = parts["reliability"] - parts["resolution"] + parts["uncertainty"] + parts["binning_residual"]
    assert total == pytest.approx(metrics.brier(p, y))
    assert list(metrics.reliability(p, y)["fires"]) == [100] * 10
    shifted = np.clip(p / 3, 0, 1)
    assert metrics.recalibrate_intercept(shifted, y).sum() == pytest.approx(y.sum(), abs=1e-6)
    assert metrics.top_share(p, y)["fires_in_top"] == 100
    assert metrics.calibration_sentence(0.06, 0.01) and metrics.calibration_sentence(0.06, 0.03) is None
    assert metrics.calibration_sentence(0.04, 0.0) is None


def passing() -> metrics.CriterionInput:
    return metrics.CriterionInput(
        gain=0.08, low_week_country=0.03, low_week=0.01, high_week_country=0.12, high_week=0.14,
        gain_by_year={2024: 0.06, 2025: 0.09}, low_by_year={2024: 0.01, 2025: 0.02}, brier_model=0.07,
        brier_b0=0.08, brier_model_by_year={2024: 0.06, 2025: 0.08}, brier_b0_by_year={2024: 0.07, 2025: 0.09},
    )


def test_criterion_a_met_with_its_mandatory_mentions():
    plain = metrics.verdict_a(passing(), gain_ns=0.06, gain_j1=0.05)
    assert plain.met and plain.headline == "critère atteint" and not plain.mentions
    both = metrics.verdict_a(passing(), gain_ns=0.049, gain_j1=0.01)
    assert both.headline == ("critère atteint, porté par les variables locales tirées du centroïde du périmètre "
                             "final, non confirmé sans la météo du jour J")
    assert metrics.verdict_a(passing(), 0.06, 0.02).mentions == ("non confirmé sans la météo du jour J",)
    with pytest.raises(CheckFailed):
        metrics.verdict_a(passing(), None, 0.1)
    assert metrics.formulation_b(passing())


@pytest.mark.parametrize("change, missed, modality", [
    ({"gain_by_year": {2024: 0.019, 2025: 0.12}}, [3], "gain non reproduit sur les deux années"),
    ({"gain_by_year": {2024: 0.0, 2025: 0.12}, "low_week": -0.01}, [2, 3],
     "gain non reproduit sur les deux années"),
    ({"low_week": 0.0}, [2], "pas de gain démontré"),
    ({"low_week_country": -0.01, "gain": 0.04}, [1, 2], "pas de gain démontré"),
    ({"gain": 0.0499}, [1], "gain positif sous la barre"),
    ({"gain": 0.03, "gain_by_year": {2024: 0.01, 2025: 0.05}}, [1, 3], "gain positif sous la barre"),
    ({"brier_model": 0.081}, [4], None),
])
def test_criterion_a_not_met(change, missed, modality):
    verdict = metrics.verdict_a(replace(passing(), **change), 0.0, 0.0)
    assert not verdict.met and not verdict.mentions
    assert [k for k, ok in verdict.conditions.items() if not ok] == missed
    assert verdict.modality == modality
    assert verdict.headline.startswith("critère non atteint")
    assert "pas de gain" not in verdict.headline or "pas de gain démontré" in verdict.headline


def test_criterion_thresholds_are_inclusive_where_the_protocol_says_so():
    edge = replace(passing(), gain=0.05, gain_by_year={2024: 0.02, 2025: 0.02})
    assert metrics.verdict_a(edge, 0.1, 0.1).met
    assert not metrics.verdict_a(replace(edge, brier_model=edge.brier_b0), 0.1, 0.1).met
