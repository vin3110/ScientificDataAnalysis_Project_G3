import matplotlib.pyplot as plt
import numpy as np

from data_loader import (
    load_municipalities,
    load_population_density,
    load_population,
    load_infections,
)
from data_processing import (
    match_municipalities,
    match_values,
    aggregate_values,
    calculate_rate,
)


PATH = "../../graphs/population_density/"


def main(year=2022, top=10):
    municipalities = load_municipalities()
    names, density = load_population_density(year)

    # Select the densest municipalities.
    matched = match_municipalities(municipalities, names)
    density = match_values(matched, names, density)

    cities = matched[np.argsort(density)[::-1][:top]]
    remaining = np.setdiff1d(matched, cities)

    months = range(1, 13)
    rates = np.full((len(cities), 12), np.nan)
    remaining_rates = np.full(12, np.nan)

    # Calculate monthly infection rates.
    for month in months:
        population_names, population = load_population(year, month)
        infection_names, infections = load_infections(year, month)

        matched = match_municipalities(
            municipalities, names, population_names, infection_names
        )

        pop = match_values(matched, population_names, population)
        cases = aggregate_values(matched, infection_names, infections)
        monthly_rates = calculate_rate(cases, pop)

        # Combined infection rate for remaining municipalities.
        mask = np.isin(matched, remaining)

        remaining_rates[month - 1] = calculate_rate(
            cases[mask].sum(), pop[mask].sum()
        )

        # Individual rates for the densest municipalities.
        for i, city in enumerate(cities):
            if city in matched:
                rates[i, month - 1] = monthly_rates[matched == city].item()

    # Plot monthly infection rates.
    for city, city_rates in zip(cities, rates):
        plt.plot(months, city_rates, marker="o", label=city)

    plt.plot(
        months,
        remaining_rates,
        color="black",
        linestyle="--",
        linewidth=2.5,
        label="Remaining municipalities",
    )

    plt.xticks(
        months,
        [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ],
    )

    plt.xlabel("Month")
    plt.ylabel("Reported infections per 100,000 inhabitants")
    plt.title(
        f"Monthly infection rates in the {len(cities)} "
        f"densest municipalities ({year})"
    )

    plt.legend()
    plt.tight_layout()
    plt.savefig(PATH + f"monthly_comparisons_{year}.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
