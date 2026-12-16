import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from data_loader import load_population, load_population_density


def main(year=2022):
    years = (2021, 2022)
    data = Path("data")
    results = Path("results/overview")
    results.mkdir(parents=True, exist_ok=True)

    def save(name, title, xlabel, ylabel, period):
        plt.title(f"{title} ({period})")
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(results / f"{name}_{period}.png", dpi=300)
        plt.close()

    regions = pd.read_csv(data / "gemeenten.csv", sep=";")
    names = regions["Gemeentenaam"].str.strip().dropna().unique()

    infections = pd.concat(
        [
            pd.read_csv(data / "besmettingen_03102021.csv", sep=";"),
            pd.read_csv(data / "besmettingen.csv", sep=";"),
        ],
        ignore_index=True,
    )

    infections["date"] = pd.to_datetime(
        infections["Date_of_publication"], errors="coerce"
    )
    infections["cases"] = pd.to_numeric(
        infections["Total_reported"], errors="coerce"
    )
    infections["municipality"] = infections["Municipality_name"].str.strip()

    infections = infections[infections["date"].dt.year.isin(years)].dropna(
        subset=["cases"]
    )

    coverage = {}

    for current_year in years:
        pop_names, population = load_population(current_year)
        density_names, density = load_population_density(current_year)

        pop = pd.Series(population, index=pop_names, name="population")
        den = pd.Series(density, index=density_names, name="density")

        pop = pop[pop.index.isin(names) & (pop > 0)]
        den = den[den.index.isin(names) & (den > 0)]

        annual = infections[infections["date"].dt.year == current_year]
        cases = annual.groupby("municipality")["cases"].sum()
        cases = cases[cases.index.isin(names)]

        matched = pd.concat(
            [pop, den, cases.rename("cases")], axis=1, join="inner"
        ).dropna()

        if matched.empty:
            raise ValueError(f"No matched municipality data for {current_year}")

        rates = matched["cases"] / matched["population"] * 100_000

        coverage[current_year] = {
            "Reference": len(names),
            "Population": len(pop),
            "Density": len(den),
            "Infections": len(cases),
            "All matched": len(matched),
        }

        # Annual infection rate distribution
        plt.figure()
        plt.hist(rates, bins=30)

        save(
            "infection_rate_distribution",
            "Annual reported infection rates",
            "Reported infections per 100,000 inhabitants",
            "Municipalities",
            current_year,
        )

        if current_year == year:

            # Population density distribution
            plt.figure()
            plt.hist(den, bins=30)
            plt.axvline(den.mean(), linestyle="--", label="Mean")
            plt.axvline(den.median(), linestyle="--", label="Median")
            plt.legend()

            save(
                "density_distribution",
                "Population density distribution",
                "Inhabitants/km²",
                "Municipalities",
                year,
            )

            # Top 10 densest municipalities
            plt.figure()
            den.nlargest(10).sort_values().plot.barh()

            save(
                "densest_municipalities",
                "10 densest municipalities",
                "Inhabitants/km²",
                "Municipality",
                year,
            )

            # Population vs. population density
            plt.figure()
            plt.scatter(matched["population"], matched["density"])
            plt.xscale("log")
            plt.yscale("log")

            save(
                "population_vs_density",
                "Population vs. population density",
                "Inhabitants (log scale)",
                "Inhabitants/km² (log scale)",
                year,
            )

    # Daily reported infections with a 14-day rolling mean
    # National totals include reports without a municipality name.
    daily = infections.groupby("date")["cases"].sum().sort_index()
    daily = daily.asfreq("D")

    smoothed = daily.rolling(
        window=14,
        center=True,
        min_periods=14,
    ).mean()

    plt.figure()
    plt.plot(
        smoothed.index,
        smoothed,
        label="14-day rolling mean",
    )
    plt.legend()
    plt.gcf().autofmt_xdate()

    save(
        "daily_infections",
        "Daily reported infections",
        "Publication date",
        "Reported infections (14-day average)",
        "2021-2022",
    )

    # Municipality data availability
    coverage = pd.DataFrame(coverage)

    plt.figure()
    coverage.plot.barh(ax=plt.gca())

    save(
        "data_availability",
        "Municipality data availability",
        "Municipalities",
        "Dataset",
        "2021-2022",
    )

    print(coverage.to_string())
    print(f"Plots saved to {results}")


if __name__ == "__main__":
    main()
