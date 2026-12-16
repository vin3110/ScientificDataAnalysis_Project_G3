import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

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


def main(year=2021):
    # Load data.
    municipalities = load_municipalities()
    density_names, density = load_population_density(year)

    months = range(2, 13)

    pearson_correlations = []
    spearman_correlations = []
    lower = []
    upper = []

    for month in months:
        # Load monthly data.
        previous_population_names, previous_population = load_population(
            year, month - 1
        )
        population_names, population = load_population(year, month)

        previous_infection_names, previous_infections = load_infections(
            year, month - 1
        )
        infection_names, infections = load_infections(year, month)

        # Match municipalities.
        matched = match_municipalities(
            municipalities,
            density_names,
            previous_population_names,
            population_names,
            previous_infection_names,
            infection_names,
        )

        matched_density = match_values(matched, density_names, density)

        previous_population = match_values(
            matched, previous_population_names, previous_population
        )
        population = match_values(matched, population_names, population)

        previous_infections = aggregate_values(
            matched, previous_infection_names, previous_infections
        )
        infections = aggregate_values(matched, infection_names, infections)

        # Calculate infection rates.
        previous_rate = calculate_rate(previous_infections, previous_population)
        infection_rate = calculate_rate(infections, population)

        # Remove invalid values.
        valid = np.isfinite(matched_density)
        valid &= np.isfinite(previous_rate)
        valid &= np.isfinite(infection_rate)
        valid &= previous_rate > 0
        valid &= infection_rate >= 0

        matched_density = matched_density[valid]
        previous_rate = previous_rate[valid]
        infection_rate = infection_rate[valid]

        # Calculate percentage growth.
        growth = (infection_rate - previous_rate) / previous_rate * 100

        # Check sufficient variation.
        if (
            len(growth) < 4
            or np.std(matched_density) == 0
            or np.std(growth) == 0
        ):
            pearson_correlations.append(np.nan)
            spearman_correlations.append(np.nan)
            lower.append(np.nan)
            upper.append(np.nan)

            print(f"Month {month}: insufficient data or variation")
            continue

        # Calculate correlations.
        pearson = pearsonr(matched_density, growth)
        spearman = spearmanr(matched_density, growth)
        ci = pearson.confidence_interval(0.95)

        pearson_correlations.append(pearson.statistic)
        spearman_correlations.append(spearman.statistic)
        lower.append(ci.low)
        upper.append(ci.high)

        # Print results.
        print(f"\nMonth {month}")
        print(f"Municipalities: {len(growth)}")
        print(f"Excluded: {len(matched) - len(growth)}")
        print(f"Pearson r: {pearson.statistic:.3f}")
        print(f"Pearson p: {pearson.pvalue:.4e}")
        print(f"95% CI: [{ci.low:.3f}, {ci.high:.3f}]")
        print(f"Spearman rho: {spearman.statistic:.3f}")
        print(f"Spearman p: {spearman.pvalue:.4e}")

    # Plot results.
    plt.figure()

    plt.plot(months, pearson_correlations, marker="o", label="Pearson r")
    plt.plot(months, spearman_correlations, marker="o", label="Spearman rho")
    plt.fill_between(months, lower, upper, alpha=0.2, label="Pearson 95% CI")

    plt.axhline(0, color="gray", linestyle="--")
    plt.xticks(months)
    plt.ylim(-1, 1)

    plt.xlabel("Month")
    plt.ylabel("Correlation with infection growth")
    plt.title(f"Monthly infection growth vs. population density ({year})")
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"figures/correlation_growth_{year}.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
