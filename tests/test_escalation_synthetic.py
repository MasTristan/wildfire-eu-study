"""The whole program on synthetic fires with a known answer, with small LightGBM settings.

Planted signal: G clearly positive and the criterion can be met. Null target: G
near zero and the criterion fails. Targets dealt again by ISO week x country: the
signal disappears. The same runs exercise checks C5 to C7 and the exploratory
analyses.
"""

import m00_spec as spec
import m06_pipeline as pipeline
import m08_run as program
import m10_synthetic as synthetic
import numpy as np
import pytest
from m00_spec import CheckFailed

SETTINGS = synthetic.SMALL_SETTINGS
FIRES_PER_YEAR = 400


def gains(report) -> dict:
    return report.tables["gains.csv"].set_index(["analysis", "scope"]).to_dict("index")


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    folder = tmp_path_factory.mktemp("planted")
    assembly = synthetic.synthetic_assembly(FIRES_PER_YEAR, "planted")
    report = synthetic.run_synthetic(assembly, SETTINGS, folder, analyses=None, with_exploratory=True)
    return assembly, report


def test_a_planted_signal_is_recovered_and_the_criterion_can_pass(planted):
    _, report = planted
    g = gains(report)
    assert g["main", "pooled"]["gain"] > 0.10
    for year in ("2024", "2025"):
        assert g["main", year]["gain"] > 0.05
    assert g["main", "pooled"]["low_week_country"] > 0 and g["main", "pooled"]["low_week"] > 0
    assert report.verdict.met and all(report.verdict.conditions.values())
    # the planted drivers are day-J weather, so the J-1 variant carries its mandatory mention
    assert g["j1", "pooled"]["gain"] < 0.05
    assert report.verdict.mentions == ("non confirmé sans la météo du jour J",)
    assert report.verdict.headline.startswith("critère atteint")
    assert "**critère atteint" in report.text and "S5" in report.text and "ce n'est pas" not in report.text


def test_every_declared_table_comes_out(planted):
    assembly, report = planted
    tables = report.tables
    sensitivities = tables["sensitivities.csv"].set_index("sensitivity")
    assert list(sensitivities.index) == list(spec.SENSITIVITIES)
    assert sensitivities.loc["S4", "status"] != "faite"
    assert (sensitivities.drop(index="S4")["status"] == "faite").all()
    assert sensitivities.loc["S2", "fires"] < sensitivities.loc["J-1", "fires"]
    assert sensitivities.loc["S6", "fires"] == ((assembly.frame["year"] >= 2024)
                                                 & (assembly.frame["country_key"] != "TR")).sum()
    assert np.isnan(sensitivities.loc["S5", "low_week_country"]) and np.isfinite(sensitivities.loc["S5", "low_week"])
    metric = tables["metrics.csv"].set_index(["analysis", "scope", "model"])
    for name in ("b0", "full", "b1", "b2", "b3", "b4", "b5"):
        assert ("main", "pooled", name) in metric.index
    assert ("pp", "pooled", "b4_pp") in metric.index and ("j1", "pooled", "b1_j1") in metric.index
    tuned = set(map(tuple, tables["tuning.csv"][["target", "model"]].to_numpy()))
    assert ("y1000", "full") in tuned and ("y1000", "b4") in tuned and ("y500", "b2_pp") in tuned
    assert len(tables["b3_grid.csv"].query("chosen")) == 2
    assert set(tables["exploratory_e3.csv"]["family"]) == set(spec.FAMILIES)
    assert set(tables["exploratory_e4.csv"]["family"]) == set(spec.FAMILIES)
    e3 = tables["exploratory_e3.csv"].set_index("family")
    assert e3.loc["weather_j", "observed"] and e3["relative_increase"].idxmax() == "weather_j"
    assert set(tables["exploratory_e2.csv"]["data"]) == {"folds", "evaluated years"}
    assert len(tables["exploratory_e5.csv"]) > 0 and list(tables["exploratory_e6.csv"]["model"])[0] == "full"
    assert not set(spec.TARGET_HA) & set(tables["predictions"].columns)
    assert len(tables["predictions"]) == 2 * FIRES_PER_YEAR


def test_outputs_are_written_by_the_seal_only(planted, tmp_path):
    _, report = planted
    from m05_holdout import MARKER, open_single_pass, seal

    out = seal(open_single_pass(True, lambda: "synthetic", tmp_path / "pass"), report.writers())
    names = {p.name for p in out.iterdir()}
    assert {MARKER, "verdict.md", "verdict.json", "gains.csv", "metrics.csv", "predictions.parquet"} <= names


@pytest.mark.parametrize("case", ["null", "shuffled"])
def test_without_a_signal_the_gain_is_near_zero_and_the_criterion_fails(case, tmp_path):
    assembly = synthetic.synthetic_assembly(FIRES_PER_YEAR, "null" if case == "null" else "planted")
    if case == "shuffled":
        shuffled = synthetic.shuffle_target_by_block(assembly)
        assert shuffled.frame["y500"].sum() == assembly.frame["y500"].sum()
        assert (shuffled.frame["y500"] != assembly.frame["y500"]).any()
        assembly = shuffled
    report = synthetic.run_synthetic(assembly, SETTINGS, tmp_path)
    g = gains(report)
    assert abs(g["main", "pooled"]["gain"]) < 0.03
    assert not report.verdict.met
    assert report.verdict.headline.startswith("critère non atteint")
    assert not report.verdict.conditions[1]


def test_the_rehearsal_runs_without_the_token_and_is_not_a_verdict():
    assembly = synthetic.synthetic_assembly(250)
    # the holdout labels are never loaded for a rehearsal
    assembly.frame.loc[assembly.frame["year"] >= 2024, list(spec.TARGET_HA)] = np.nan
    report = program.run_program(assembly, spec.REHEARSAL_SPLIT, SETTINGS, analyses=("main", "j1", "ns"),
                                 with_exploratory=False)
    assert "ce n'est pas un verdict" in report.text
    assert set(report.tables["gains.csv"]["scope"]) == {"pooled", "2022", "2023"}


def test_c6_stops_a_model_that_reads_the_evaluated_target(monkeypatch):
    honest = pipeline.predict_all

    def leaking(assembly, split, *args):
        out = honest(assembly, split, *args)
        read = assembly.frame["y500"].to_numpy()[out.eval_rows]
        run = out.targets["y500"]
        run.predictions["full"] = np.where(np.nan_to_num(read) > 0, 0.9, run.predictions["full"])
        return out

    monkeypatch.setattr(pipeline, "predict_all", leaking)
    with pytest.raises(CheckFailed, match="C6"):
        program.run_program(synthetic.synthetic_assembly(250), spec.REHEARSAL_SPLIT, SETTINGS,
                            analyses=("main", "j1", "ns"), with_exploratory=False)


def test_c7_stops_a_pipeline_that_scores_well_on_permuted_labels(monkeypatch):
    monkeypatch.setattr(pipeline, "permuted_label_skill", lambda *args: 0.2)
    with pytest.raises(CheckFailed, match="C7"):
        program.run_program(synthetic.synthetic_assembly(250), spec.REHEARSAL_SPLIT, SETTINGS,
                            analyses=("main", "j1", "ns"), with_exploratory=False)
