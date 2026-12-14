# Make sure to download https://data.rivm.nl/covid-19/COVID-19_vaccinatiegraad_per_gemeente_per_week_leeftijd.csv
# and https://data.rivm.nl/covid-19/COVID-19_aantallen_gemeente_per_dag.csv
# and https://data.rivm.nl/covid-19/COVID-19_aantallen_gemeente_per_dag_tm_03102021.csv
# and put it in your data/ directory before running

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

FILEPATH_VACCINES = "../data/COVID-19_vaccinatiegraad_per_gemeente_per_week_leeftijd.csv"
FILEPATH_MUNICIPALITIES_UNTIL_03102021 = "../data/COVID-19_aantallen_gemeente_per_dag_tm_03102021.csv"
FILEPATH_MUNICIPALITIES_FROM_04102021 = "../data/COVID-19_aantallen_gemeente_per_dag.csv"
GRAPH_DIR = "../graphs/"

def read_vac(year):
    filepath = Path(FILEPATH_VACCINES)
    if not filepath.exists():
        raise FileNotFoundError("Failed to find vaccine data")

    cols_vac = [
        "Date_of_statistics",
        "Populatie",
        "Region_level",
        "Region_name",
        "Coverage_primary_partly", # At least one vaccination
        "Coverage_primary_completed", # Completed basic series of vaccinations
        "Coverage_repeat_vaccination_autumn_round" # Repeated vaccinations
    ]

    dtypes = {
        "Date_of_statistics": "str",
        "Populatie": "int",
        "Region_level": "str",
        "Region_name": "str",
        "Coverage_primary_partly": "str",
        "Coverage_primary_completed": "str",
        "Coverage_repeat_vaccination_autumn_round": "str"
    }

    df = pd.read_csv(filepath, sep=";", usecols=cols_vac, dtype=dtypes, parse_dates=["Date_of_statistics"])

    # Filter out safety regions
    df = df.drop(df[df.Region_level != "Gemeente"].index)
    df = df.drop(columns="Region_level")

    # Select year
    df = df[df["Date_of_statistics"].dt.year == year]

    # Convert datetime to week numbers
    df["Date"] = df["Date_of_statistics"].dt.to_period("W")
    df = df.drop(columns="Date_of_statistics")

    # Replace placeholders with values
    int_cols = [
        "Coverage_primary_partly",
        "Coverage_primary_completed",
        "Coverage_repeat_vaccination_autumn_round"
    ]

    df[int_cols] = (
        df[int_cols]
        .replace({
            "<=5": "5",
            ">=95": "95",
            "9999": np.nan
        })
        .astype(float)
    )

    # Combine age groups
    df["Partly_vaccinated"] = df["Coverage_primary_partly"] * df["Populatie"] / 100
    df["Fully_vaccinated"] = df["Coverage_primary_completed"] * df["Populatie"] / 100
    df["Extra_vaccinated"] = df["Coverage_repeat_vaccination_autumn_round"] * df["Populatie"] / 100

    df = (
        df.groupby(["Region_name", "Date"])
        .agg(
            Population=("Populatie", "sum"),
            Partly_vaccinated=("Partly_vaccinated", lambda x: x.sum(min_count=4)),
            Fully_vaccinated=("Fully_vaccinated", lambda x: x.sum(min_count=4)),
            Extra_vaccinated=("Extra_vaccinated", lambda x: x.sum(min_count=4))
        )
        .reset_index()
    )

    percent_cols = [
        "Partly_vaccinated",
        "Fully_vaccinated",
        "Extra_vaccinated"
    ]

    for col in percent_cols:
        df[col] = df[col] / df["Population"] * 100

    # Drop NaN rows
    df = df.dropna()

    return df


def read_mun(df_vac: pd.DataFrame, year):
    """
        df_vac (pd.Dataframe): Used to retrieve population of municipalities
    """
    filepath_before = Path(FILEPATH_MUNICIPALITIES_UNTIL_03102021)
    if not filepath_before.exists():
        raise FileNotFoundError("Failed to find municipality data until 3-10-2021")

    filepath_after = Path(FILEPATH_MUNICIPALITIES_FROM_04102021)
    if not filepath_after.exists():
        raise FileNotFoundError("Failed to find municipality data from 4-10-2021")

    cols_mun = [
        "Date_of_publication",
        "Municipality_name",
        "Total_reported",
        "Deceased"
    ]

    dtypes = {
        "Date_of_publication": "str",
        "Municipality_name": "str",
        "Total_reported": "int",
        "Deceased": "int"
    }

    df_before = pd.read_csv(filepath_before, sep=";", usecols=cols_mun, dtype=dtypes, parse_dates=["Date_of_publication"])
    df_after = pd.read_csv(filepath_after, sep=";", usecols=cols_mun, dtype=dtypes, parse_dates=["Date_of_publication"])

    df = pd.concat([df_before, df_after], ignore_index=True).reset_index()

    # Select year
    df = df[df["Date_of_publication"].dt.year == year]

    # Replace placeholders with values
    int_cols = [
        "Total_reported",
        "Deceased"
    ]

    df[int_cols] = df[int_cols].replace({9999: np.nan})

    # Convert days to weeks
    df["Date"] = df["Date_of_publication"].dt.to_period("W")
    df = df.drop(columns="Date_of_publication")

    df = (
        df.groupby(["Municipality_name", "Date"])
        .agg(
            Total_reported=("Total_reported", "sum"),
            Deceased=("Deceased", "sum")
        )
        .reset_index()
    )

    # Add population column
    population = (
        df_vac[["Region_name", "Population"]]
        .drop_duplicates(subset="Region_name")
    )

    df = df.merge(
        population,
        left_on="Municipality_name",
        right_on="Region_name",
        how="left",
        validate="many_to_one"
    )

    # Infections and deaths per 100,000
    df["Infections_per_100k"] = (
        df["Total_reported"] / df["Population"] * 100000
    )

    df["Deaths_per_100k"] = (
        df["Deceased"] / df["Population"] * 100000
    )

    # Drop NaN rows
    df = df.dropna()

    return df


def merge_vac_mun(df_vac: pd.DataFrame, df_mun: pd.DataFrame):
    df = df_vac.merge(
        df_mun,
        left_on=["Region_name", "Date"],
        right_on=["Municipality_name", "Date"],
        suffixes=["", "_mun"]
    )

    # Remove duplicate columns
    df = df.drop(columns=[
        "Municipality_name",
        "Region_name_mun",
        "Population_mun"
    ])

    return df


def vac_per_week(df: pd.DataFrame, year, col: str):
    valid = {"Partly", "Fully", "Extra"}
    if col not in valid:
        raise ValueError(col)

    for municipality, group in df.groupby("Region_name"):
        plt.plot(
            group["Date"].dt.to_timestamp(),
            group[col + "_vaccinated"]
        )

    plt.xlabel("Week")
    plt.ylabel("Vaccinated population (%)")
    plt.title(col + " vaccinated per municipality in " + str(year))
    plt.savefig(GRAPH_DIR + f"vaccinations/{col.lower()}_vaccinated_per_week_{year}.png")
    plt.show()


def mun_per_week(df: pd.DataFrame, year, col: str):
    valid = {"Infections", "Deaths"}
    if col not in valid:
        raise ValueError(col)

    for municipality, group in df.groupby("Municipality_name"):
        plt.plot(
            group["Date"].dt.to_timestamp(),
            group[col + "_per_100k"]
        )

    plt.xlabel("Week")
    plt.ylabel(col + " per 100,000 inhabitants")
    plt.title(col + " per municipality in " + str(year))
    plt.savefig(GRAPH_DIR + f"{col.lower()}_per_week_{year}.png")
    plt.show()


def mun_per_vaccinations(df: pd.DataFrame, col: str, regr=None, ci=None):
    valid = {"Infections", "Deaths"}
    if col not in valid:
        raise ValueError(col)

    first = True
    for municipality, group in df.groupby("Region_name"):
        plt.scatter(
            group["Partly_vaccinated"],
            group[col + "_per_100k"],
            color="tab:blue",
            alpha=0.5,
            label="Municipalities" if first else None
        )
        first = False

    if regr is not None:
        slope, intercept = regr
        min_vac = df["Partly_vaccinated"].min()
        max_vac = df["Partly_vaccinated"].max()
        xs = np.linspace(min_vac, max_vac, 10)
        ys = slope*xs + intercept
        plt.plot(xs, ys, label="Linear regression model", color="tab:red")

        if ci is not None:
            lower_slope = ci[0, 0]
            lower_intercept = ci[0, 1]
            ys1 = lower_slope*xs + lower_intercept

            upper_slope = ci[1, 0]
            upper_intercept = ci[1, 1]
            ys2 = upper_slope*xs + upper_intercept

            plt.fill_between(xs, ys1, ys2, label="95% CI", color="tab:red", alpha=0.5)


    plt.xlabel("Vaccinated population (%)")
    plt.ylabel(col + " per 100,000 inhabitants")
    plt.title(col + " vs. vaccinations in first half 2021")
    plt.legend()
    plt.savefig(GRAPH_DIR + f"vaccinations/{col.lower()}_per_vaccinations_2021.png")
    plt.show()


def correlations(df: pd.DataFrame):
    infections = df[["Partly_vaccinated", "Infections_per_100k"]].corr().loc["Infections_per_100k", "Partly_vaccinated"]
    deaths = df[["Partly_vaccinated", "Deaths_per_100k"]].corr().loc["Deaths_per_100k", "Partly_vaccinated"]

    return infections, deaths


def correlation_bootstrap(df: pd.DataFrame, rng: np.random.Generator, B: int):
    groups = [g for _, g in df.groupby("Region_name")]
    n = len(groups)

    corrs = np.empty((B, 2))

    for i in range(B):
        indices = rng.integers(0, n, size=n)

        resample = pd.concat(
            [groups[j] for j in indices],
            ignore_index=True
        )

        corr = resample[
            ["Partly_vaccinated", "Infections_per_100k", "Deaths_per_100k"]
        ].corr()

        corrs[i] = [
            corr.loc["Infections_per_100k", "Partly_vaccinated"],
            corr.loc["Deaths_per_100k", "Partly_vaccinated"]
        ]

    return np.quantile(corrs, [0.025, 0.975], axis=0)


def regression(df: pd.DataFrame, col: str):
    reg = LinearRegression().fit(df[["Partly_vaccinated"]], df[col + "_per_100k"])
    return *reg.coef_, reg.intercept_


def regression_bootstrap(df: pd.DataFrame, rng: np.random.Generator, B: int):
    groups = [g for _, g in df.groupby("Region_name")]
    n = len(groups)

    regs_infs = np.empty((B, 2))
    regs_deaths = np.empty((B, 2))

    for i in range(B):
        indices = rng.integers(0, n, size=n)

        resample = pd.concat(
            [groups[j] for j in indices],
            ignore_index=True
        )

        reg_infs = LinearRegression().fit(resample[["Partly_vaccinated"]], resample["Infections_per_100k"])
        reg_deaths = LinearRegression().fit(resample[["Partly_vaccinated"]], resample["Deaths_per_100k"])


        regs_infs[i] = [
            *reg_infs.coef_,
            reg_infs.intercept_
        ]

        regs_deaths[i] = [
            *reg_deaths.coef_,
            reg_deaths.intercept_
        ]

    return np.quantile(regs_infs, [0.025, 0.975], axis=0), np.quantile(regs_deaths, [0.025, 0.975], axis=0)


def cum_mun_per_vaccinations(df: pd.DataFrame, col: str, regr=None, ci=None):
    valid = {"Infections", "Deaths"}
    if col not in valid:
        raise ValueError(col)

    plt.scatter(
        df["Partly_vaccinated"],
        df[col + "_per_100k"],
        color="tab:blue",
        alpha=0.5,
        label="Municipalities"
    )


    if regr is not None:
        slope, intercept = regr
        min_vac = df["Partly_vaccinated"].min()
        max_vac = df["Partly_vaccinated"].max()
        xs = np.linspace(min_vac, max_vac, 10)
        ys = slope*xs + intercept
        plt.plot(xs, ys, label="Linear regression model", color="tab:red")

        if ci is not None:
            lower_slope = ci[0, 0]
            lower_intercept = ci[0, 1]
            ys1 = lower_slope*xs + lower_intercept

            upper_slope = ci[1, 0]
            upper_intercept = ci[1, 1]
            ys2 = upper_slope*xs + upper_intercept

            plt.fill_between(xs, ys1, ys2, label="95% CI", color="tab:red", alpha=0.5)


    plt.xlabel("Mean vaccinated population (%)")
    plt.ylabel(col + " per 100,000 inhabitants")
    plt.title(col + " vs. mean vaccinations in first half 2021")
    plt.legend()
    plt.savefig(GRAPH_DIR + f"vaccinations/cum_{col.lower()}_per_mean_vaccinations_2021.png")
    plt.show()


def cum_correlation_bootstrap(df: pd.DataFrame, rng: np.random.Generator, B: int):
    n = len(df)
    corrs = np.empty((B, 2))

    for i in range(B):
        indices = rng.integers(0, n, size=n)
        resample = df.iloc[indices]

        corr = resample[
            ["Partly_vaccinated", "Infections_per_100k", "Deaths_per_100k"]
        ].corr()

        corrs[i] = [
            corr.loc["Infections_per_100k", "Partly_vaccinated"],
            corr.loc["Deaths_per_100k", "Partly_vaccinated"]
        ]

    return np.quantile(corrs, [0.025, 0.975], axis=0)


def cum_regression_bootstrap(df: pd.DataFrame, rng: np.random.Generator, B: int):
    n = len(df)

    regs_infs = np.empty((B, 2))
    regs_deaths = np.empty((B, 2))

    for i in range(B):
        indices = rng.integers(0, n, size=n)
        resample = df.iloc[indices]

        reg_infs = LinearRegression().fit(
            resample[["Partly_vaccinated"]],
            resample["Infections_per_100k"]
        )

        reg_deaths = LinearRegression().fit(
            resample[["Partly_vaccinated"]],
            resample["Deaths_per_100k"]
        )

        regs_infs[i] = [
            reg_infs.coef_[0],
            reg_infs.intercept_
        ]

        regs_deaths[i] = [
            reg_deaths.coef_[0],
            reg_deaths.intercept_
        ]

    ci_infs = np.quantile(regs_infs, [0.025, 0.975], axis=0)
    ci_deaths = np.quantile(regs_deaths, [0.025, 0.975], axis=0)

    return ci_infs, ci_deaths


def main():
    rng = np.random.default_rng(1284)
    year = 2021

    df_vac = read_vac(year)
    df_mun = read_mun(df_vac, year)
    df_all = merge_vac_mun(df_vac, df_mun)

    print("Finished reading data\n")

    vac_per_week(df_vac, year, "Partly")
    vac_per_week(df_vac, year, "Fully")

    if year > 2021:
        # Extra vaccinations started in 2022
        vac_per_week(df_vac, year, "Extra")

    mun_per_week(df_mun, year, "Infections")
    mun_per_week(df_mun, year, "Deaths")

    if year > 2021:
        exit()
    # Only views first half of 2021 because the most vaccinations were in that time period
    cutoff_date = pd.Period("2021-07-01", freq="W")
    df_all = df_all[df_all["Date"] <= cutoff_date]

    # Correlation coefficients
    pearson_infections, pearson_deaths = correlations(df_all)
    ci = correlation_bootstrap(df_all, rng, 100)

    print("Infections correlation:", round(pearson_infections, 3))
    print("Infections correlation 95% CI:")
    print(f"[{ci[0, 0]:.3f}, {ci[1, 0]:.3f}]")

    print("Deaths correlation:", round(pearson_deaths, 3))
    print("Deaths correlation 95% CI:")
    print(f"[{ci[0, 1]:.3f}, {ci[1, 1]:.3f}]\n")

    # Infections plot and regression model
    coef, intercept = regression(df_all, "Infections")
    ci_infs, ci_deaths = regression_bootstrap(df_all, rng, 100)

    print("Infections LRM parameters:")
    print(f"slope: {coef:.3f}")
    print(f"intercept: {intercept:.3f}")
    print("Infections slope 95% CI:")
    print(f"[{ci_infs[0, 0]:.3f}, {ci_infs[1, 0]:.3f}]")
    print("Infections intercept 95% CI:")
    print(f"[{ci_infs[0, 1]:.3f}, {ci_infs[1, 1]:.3f}]\n")
    mun_per_vaccinations(df_all, "Infections", (coef, intercept), ci_infs)

    # Deaths plot and regression model
    coef, intercept = regression(df_all, "Deaths")
    print("Deaths LRM parameters:")
    print(f"slope: {coef:.3f}")
    print(f"intercept: {intercept:.3f}")
    print("Deaths slope 95% CI:")
    print(f"[{ci_deaths[0, 0]:.3f}, {ci_deaths[1, 0]:.3f}]")
    print("Deaths intercept 95% CI:")
    print(f"[{ci_deaths[0, 1]:.3f}, {ci_deaths[1, 1]:.3f}]\n")
    mun_per_vaccinations(df_all, "Deaths", (coef, intercept), ci_deaths)


    # Aggregate weeks
    df_all = (
        df_all.groupby("Region_name", as_index=False)
        .agg({
            "Partly_vaccinated": "mean",
            "Infections_per_100k": "sum",
            "Deaths_per_100k": "sum"
        })
    )

    # Correlation coefficients
    pearson_infections, pearson_deaths = correlations(df_all)
    ci = cum_correlation_bootstrap(df_all, rng, 100)

    print("Cumulated infections correlation:", round(pearson_infections, 3))
    print("Cumulated infections correlation 95% CI:")
    print(f"[{ci[0, 0]:.3f}, {ci[1, 0]:.3f}]")

    print("Cumulated deaths correlation:", round(pearson_deaths, 3))
    print("Cumulated deaths correlation 95% CI:")
    print(f"[{ci[0, 1]:.3f}, {ci[1, 1]:.3f}]\n")

    # Infections plot and regression model
    coef, intercept = regression(df_all, "Infections")
    ci_infs, ci_deaths = cum_regression_bootstrap(df_all, rng, 1000)

    print("Infections LRM parameters:")
    print(f"slope: {coef:.3f}")
    print(f"intercept: {intercept:.3f}")
    print("Infections slope 95% CI:")
    print(f"[{ci_infs[0, 0]:.3f}, {ci_infs[1, 0]:.3f}]")
    print("Infections intercept 95% CI:")
    print(f"[{ci_infs[0, 1]:.3f}, {ci_infs[1, 1]:.3f}]\n")
    cum_mun_per_vaccinations(df_all, "Infections", (coef, intercept), ci_infs)

    # Deaths plot and regression model
    coef, intercept = regression(df_all, "Deaths")
    print("Deaths LRM parameters:")
    print(f"slope: {coef:.3f}")
    print(f"intercept: {intercept:.3f}")
    print("Deaths slope 95% CI:")
    print(f"[{ci_deaths[0, 0]:.3f}, {ci_deaths[1, 0]:.3f}]")
    print("Deaths intercept 95% CI:")
    print(f"[{ci_deaths[0, 1]:.3f}, {ci_deaths[1, 1]:.3f}]\n")
    cum_mun_per_vaccinations(df_all, "Deaths", (coef, intercept), ci_deaths)

if __name__ == "__main__":
    main()
