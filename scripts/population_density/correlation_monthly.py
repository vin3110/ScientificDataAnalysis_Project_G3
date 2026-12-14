import matplotlib.pyplot as plt
from scipy.stats import pearsonr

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


def main(year=2022):
    municipalities = load_municipalities()
    density_names, density = load_population_density(year)

    months = range(1, 13)
    correlations, lower, upper = [], [], []

    # Calculate monthly correlations.
    for month in months:
        population_names, population = load_population(year, month)
        names, infections = load_infections(year, month=month)

        matched = match_municipalities(
            municipalities, density_names, population_names, names
        )

        x = match_values(matched, density_names, density)
        pop = match_values(matched, population_names, population)
        cases = aggregate_values(matched, names, infections)
        y = calculate_rate(cases, pop)

        result = pearsonr(x, y)
        ci = result.confidence_interval(0.95)

        correlations.append(result.statistic)
        lower.append(ci.low)
        upper.append(ci.high)

        print(
            f"Month {month}: "
            f"n={len(matched)}, "
            f"r={result.statistic:.3f}, "
            f"p={result.pvalue:.3e}, "
            f"95% CI=[{ci.low:.3f}, {ci.high:.3f}]"
        )

    # Plot monthly correlations.
    plt.figure()
    plt.plot(months, correlations, marker="o", label="Pearson r")
    plt.fill_between(months, lower, upper, alpha=0.2, label="95% CI")
    plt.axhline(0, color="gray", linestyle="--")
    plt.xticks(months)
    plt.ylim(-1, 1)
    plt.xlabel("Month")
    plt.ylabel("Pearson correlation")
    plt.title(f"Monthly correlation ({year})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PATH + f"correlation_monthly_{year}.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
