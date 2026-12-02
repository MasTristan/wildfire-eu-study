"""Q2, target: base rates and positive counts for candidate thresholds, by year and country group.

Quantile thresholds are the quantiles of final area in the training years only,
then applied unchanged to every year. Nothing else about the target is computed.

    uv run python notebooks/escalation/f02_target.py
"""

from __future__ import annotations

import common
import pandas as pd


def thresholds(pop: pd.DataFrame) -> dict[str, float]:
    train = pop.loc[pop["year"].isin(common.TRAIN_YEARS), "area_ha"]
    out = {f"ge{t}": float(t) for t in common.THRESHOLDS_HA}
    out |= {f"q{int(q * 100)}": float(train.quantile(q)) for q in common.QUANTILES}
    return out


def rates(df: pd.DataFrame, keys: list[str], thr: dict[str, float]) -> pd.DataFrame:
    flags = pd.DataFrame({name: df["area_ha"] >= value for name, value in thr.items()})
    g = pd.concat([df[keys], flags], axis=1).groupby(keys)
    out = g.size().rename("n").to_frame()
    for name in thr:
        out[f"pos_{name}"] = g[name].sum()
        out[f"rate_{name}"] = g[name].mean()
    return out.reset_index()


def main() -> None:
    df = common.load_perimeters()
    pop = common.population(df, years=common.ALL_YEARS)
    thr = thresholds(pop)
    common.write(pd.DataFrame({"target": list(thr), "threshold_ha": list(thr.values())}), "f02_thresholds.csv")
    common.write(rates(pop, ["year"], thr), "f02_rates_by_year.csv")
    # every group, the excluded ones included, so the population choice can be revisited
    all_groups = df[df["year"].isin(common.ALL_YEARS) & (df["area_ha"] >= common.MIN_AREA_HA)]
    common.write(rates(all_groups, ["group", "year"], thr), "f02_rates_by_group_year.csv")
    period = all_groups.assign(period=pd.cut(all_groups["year"], [2015, 2017, 2021, 2023, 2025],
                                             labels=["early_2016_2017", "train_2018_2021", "valid_2022_2023",
                                                     "holdout_2024_2025"]))
    common.write(rates(period.astype({"period": str}), ["period", "group"], thr), "f02_rates_by_period_group.csv")
    common.write(rates(period[period["group"].isin(common.EUROPE_GROUPS)].astype({"period": str}), ["period"], thr),
                 "f02_rates_by_period.csv")


if __name__ == "__main__":
    main()
