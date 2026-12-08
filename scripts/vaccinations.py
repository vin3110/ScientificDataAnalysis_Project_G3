# Make sure to download https://data.rivm.nl/covid-19/COVID-19_vaccinatiegraad_per_gemeente_per_week_leeftijd.csv
# and https://data.rivm.nl/covid-19/COVID-19_aantallen_gemeente_per_dag.csv
# and https://data.rivm.nl/covid-19/COVID-19_aantallen_gemeente_per_dag_tm_03102021.csv
# and put it in your data/ directory before running

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
    plt.savefig(GRAPH_DIR + f"{col.lower()}_vaccinated_per_week_{year}.png")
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


def mun_per_vaccinations(df: pd.DataFrame, year, col: str, cutoff_date: pd.Period | None = None):
    if cutoff_date:
        df = df[df["Date"] <= cutoff_date]

    valid = {"Infections", "Deaths"}
    if col not in valid:
        raise ValueError(col)

    for municipality, group in df.groupby("Region_name"):
        plt.scatter(
            group["Partly_vaccinated"],
            group[col + "_per_100k"]
        )

    plt.xlabel("Vaccinated population (%)")
    plt.ylabel(col + " per 100,000 inhabitants")
    plt.title(col + " per vaccinations in " + str(year))
    plt.savefig(GRAPH_DIR + f"{col.lower()}_per_vaccinations_{year}.png")
    plt.show()


def main():
    year = 2021

    df_vac = read_vac(year)
    df_mun = read_mun(df_vac, year)
    df_all = merge_vac_mun(df_vac, df_mun)

    vac_per_week(df_vac, year, "Partly")
    vac_per_week(df_vac, year, "Fully")

    if year > 2021:
        # Extra vaccinations started in 2022
        vac_per_week(df_vac, year, "Extra")

    mun_per_week(df_mun, year, "Infections")
    mun_per_week(df_mun, year, "Deaths")

    cutoff_date = pd.Period("2021-07-01", freq="W")

    mun_per_vaccinations(df_all, year, "Infections", cutoff_date)
    mun_per_vaccinations(df_all, year, "Deaths", cutoff_date)


if __name__ == "__main__":
    main()
